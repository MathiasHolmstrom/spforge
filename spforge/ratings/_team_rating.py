# team_rating_generator.py
from __future__ import annotations

from dataclasses import replace

import narwhals.stable.v2 as nw
import polars as pl
from narwhals.stable.v2 import DataFrame
from narwhals.stable.v2.typing import IntoFrameT

from spforge.data_structures import ColumnNames, GameColumnNames, TeamRatingsResult
from spforge.feature_generator._utils import _to_polars_eager, to_polars
from spforge.ratings._player_rating import (
    PlayerPerformanceRatingGenerator,
    StagedPlayerPerformanceRatingGenerator,
)
from spforge.ratings.enums import RatingKnownFeatures, RatingUnknownFeatures

TEAM_PRED_OFF_COL = "__TEAM_PREDICTED_OFF_PERFORMANCE"
TEAM_PRED_DEF_COL = "__TEAM_PREDICTED_DEF_PERFORMANCE"
TEAM_PERFORMANCE_ENTITY_ID_COL = "__team_performance_entity_id"


def _team_column_names_to_entity_column_names(
    column_names: ColumnNames | None,
) -> ColumnNames | None:
    if column_names is None:
        return None
    return ColumnNames(
        team_id=column_names.team_id,
        match_id=column_names.match_id,
        start_date=column_names.start_date,
        player_id=TEAM_PERFORMANCE_ENTITY_ID_COL,
        league=column_names.league,
        position=column_names.position,
        start_rating_group=getattr(column_names, "start_rating_group", None),
        participation_weight=column_names.participation_weight,
        projected_participation_weight=column_names.projected_participation_weight,
        defense_participation_weight=column_names.defense_participation_weight,
        projected_defense_participation_weight=(
            column_names.projected_defense_participation_weight
        ),
        update_match_id=column_names.update_match_id,
        parent_team_id=column_names.parent_team_id,
        team_players_playing_time=column_names.team_players_playing_time,
        opponent_players_playing_time=column_names.opponent_players_playing_time,
        other_values=column_names.other_values,
    )


class TeamPerformanceRatingGenerator(PlayerPerformanceRatingGenerator):
    _KNOWN_FEATURE_ALIASES = {
        str(RatingKnownFeatures.TEAM_OFF_RATING): RatingKnownFeatures.PLAYER_OFF_RATING,
        str(RatingKnownFeatures.TEAM_DEF_RATING): RatingKnownFeatures.PLAYER_DEF_RATING,
    }
    _UNKNOWN_FEATURE_ALIASES = {
        str(RatingUnknownFeatures.TEAM_PREDICTED_PERFORMANCE): (
            RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE
        ),
        str(RatingUnknownFeatures.TEAM_PREDICTED_OFF_PERFORMANCE): (
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE
        ),
        str(RatingUnknownFeatures.TEAM_PREDICTED_DEF_PERFORMANCE): (
            RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE
        ),
    }
    _OUTPUT_ALIASES = {
        str(RatingKnownFeatures.PLAYER_OFF_RATING): str(RatingKnownFeatures.TEAM_OFF_RATING),
        str(RatingKnownFeatures.PLAYER_DEF_RATING): str(RatingKnownFeatures.TEAM_DEF_RATING),
        str(RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE): str(
            RatingUnknownFeatures.TEAM_PREDICTED_PERFORMANCE
        ),
        str(RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE): str(
            RatingUnknownFeatures.TEAM_PREDICTED_OFF_PERFORMANCE
        ),
        str(RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE): str(
            RatingUnknownFeatures.TEAM_PREDICTED_DEF_PERFORMANCE
        ),
    }

    def __init__(
        self,
        performance_column: str,
        column_names: ColumnNames | GameColumnNames | None = None,
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        **kwargs,
    ):
        if isinstance(column_names, GameColumnNames):
            self._game_column_names: GameColumnNames | None = column_names
            entity_column_names = ColumnNames(
                match_id=column_names.match_id,
                start_date=column_names.start_date,
                team_id="team_id",
                player_id=TEAM_PERFORMANCE_ENTITY_ID_COL,
                league=column_names.league,
                update_match_id=column_names.update_match_id,
            )
        else:
            self._game_column_names = None
            entity_column_names = _team_column_names_to_entity_column_names(column_names)

        self._team_requested_features = list(features_out or [])
        self._team_requested_non_predictor_features = list(non_predictor_features_out or [])
        mapped_features = [
            self._KNOWN_FEATURE_ALIASES.get(str(feature), feature)
            for feature in self._team_requested_features
        ]
        mapped_non_predictor_features = [
            self._UNKNOWN_FEATURE_ALIASES.get(str(feature), feature)
            for feature in self._team_requested_non_predictor_features
        ]
        super().__init__(
            performance_column=performance_column,
            column_names=entity_column_names,
            features_out=mapped_features,
            non_predictor_features_out=mapped_non_predictor_features,
            **kwargs,
        )
        self._team_output_renames = {
            self._suffix(source): self._suffix(target)
            for source, target in self._OUTPUT_ALIASES.items()
        }

    @property
    def features_out(self):
        renames = getattr(self, "_team_output_renames", {})
        return [renames.get(column, column) for column in self._features_out]

    @property
    def history_validation_contract(self):
        if self._game_column_names is not None:
            # A wide-game row expands into two source observations; it needs a
            # truthful source-normalization replay contract, not team-row metadata.
            return None
        contract = super().history_validation_contract
        if contract is None:
            return None
        entity = TEAM_PERFORMANCE_ENTITY_ID_COL

        def renamed(columns):
            return tuple(self._team_output_renames.get(column, column) for column in columns)

        return replace(
            contract,
            key_columns=tuple(column for column in contract.key_columns if column != entity),
            future_required_columns=tuple(
                column for column in contract.future_required_columns if column != entity
            ),
            entity_columns=(self.column_names.team_id,),
            produced_columns=renamed(contract.produced_columns),
            additional_causal_produced_columns=renamed(contract.additional_causal_produced_columns),
            historical_only_produced_columns=renamed(contract.historical_only_produced_columns),
        )

    def _team_learning_source(self, df: IntoFrameT, column_names: ColumnNames | None = None):
        source = nw.from_native(df)
        if isinstance(source, nw.LazyFrame):
            source = source.collect()
        frame = source.to_polars()
        if self._game_column_names is not None:
            frame = self._convert_game_to_game_team(frame, self._game_column_names)
            column_names = None
        elif column_names is not None:
            column_names = _team_column_names_to_entity_column_names(column_names)
        return frame.with_columns(
            pl.col((column_names or self.column_names).team_id).alias(
                TEAM_PERFORMANCE_ENTITY_ID_COL
            )
        ), column_names

    def fit_calibration(self, df: IntoFrameT, column_names: ColumnNames | None = None):
        frame, names = self._team_learning_source(df, column_names)
        return super().fit_calibration(frame, names)

    def _prepare_prediction_sample_batch_input(self, df: IntoFrameT):
        frame, _ = self._team_learning_source(df)
        return super()._prepare_prediction_sample_batch_input(frame)

    @to_polars
    @nw.narwhalify
    def _fit_transform(
        self, df: IntoFrameT, column_names: ColumnNames | None = None
    ) -> DataFrame | IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        if self._game_column_names is not None:
            pl_df = self._convert_game_to_game_team(pl_df, self._game_column_names)
            column_names = None
        elif column_names is not None:
            column_names = _team_column_names_to_entity_column_names(column_names)
        pl_df = self._with_team_entity_id(pl_df)
        result = super()._fit_transform(pl_df, column_names)
        return self._restore_team_output(result, was_lazy=was_lazy)

    @to_polars
    @nw.narwhalify
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        pl_df, was_lazy = self._to_polars_eager(df)
        if self._game_column_names is not None:
            pl_df = self._convert_game_to_game_team(pl_df, self._game_column_names)
        pl_df = self._with_team_entity_id(pl_df)
        result = super()._transform_future(pl_df)
        return self._restore_team_output(result, was_lazy=was_lazy)

    def _with_team_entity_id(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            pl.col(self.column_names.team_id).alias(TEAM_PERFORMANCE_ENTITY_ID_COL)
        )

    def _restore_team_output(self, result, *, was_lazy: bool):
        native = (
            result if isinstance(result, (pl.DataFrame, pl.LazyFrame)) else nw.to_native(result)
        )
        rename_map = {
            source: target
            for source, target in self._team_output_renames.items()
            if source in native.columns and target not in native.columns
        }
        if rename_map:
            native = native.rename(rename_map)
        if TEAM_PERFORMANCE_ENTITY_ID_COL in native.columns:
            native = native.drop(TEAM_PERFORMANCE_ENTITY_ID_COL)
        if was_lazy and isinstance(native, pl.DataFrame):
            return native.lazy()
        return native

    def _convert_game_to_game_team(
        self, df: pl.DataFrame, game_column_names: GameColumnNames
    ) -> pl.DataFrame:
        """Convert game-level data (1 row per match) to game+team format (2 rows per match).

        Args:
            df: DataFrame with 1 row per match (pandas or polars)
            game_column_names: Configuration specifying column mappings

        Returns:
            DataFrame with 2 rows per match (one per team)
        """

        # Convert to polars for internal processing
        df = _to_polars_eager(df)

        gcn = game_column_names

        # Collect all columns that should be preserved (not part of team-specific data)
        base_cols = [gcn.match_id, gcn.start_date]
        if gcn.league and gcn.league in df.columns:
            base_cols.append(gcn.league)
        if gcn.update_match_id and gcn.update_match_id != gcn.match_id:
            base_cols.append(gcn.update_match_id)

        # Create team1 rows
        team1_select = base_cols + [gcn.team1_name]
        team1_rename = {gcn.team1_name: "team_id"}

        # Add performance columns for team1
        for output_col, (team1_col, _) in gcn.performance_column_pairs.items():
            if team1_col in df.columns:
                team1_select.append(team1_col)
                team1_rename[team1_col] = output_col

        team1_df = df.select([c for c in team1_select if c in df.columns]).rename(team1_rename)

        # Create team2 rows
        team2_select = base_cols + [gcn.team2_name]
        team2_rename = {gcn.team2_name: "team_id"}

        # Add performance columns for team2
        for output_col, (_, team2_col) in gcn.performance_column_pairs.items():
            if team2_col in df.columns:
                team2_select.append(team2_col)
                team2_rename[team2_col] = output_col

        team2_df = df.select([c for c in team2_select if c in df.columns]).rename(team2_rename)

        # Union team1 and team2 rows
        result_df = pl.concat([team1_df, team2_df], how="vertical")

        # Sort chronologically
        sort_cols = [gcn.start_date, gcn.match_id]
        if gcn.update_match_id and gcn.update_match_id != gcn.match_id:
            sort_cols.append(gcn.update_match_id)
        result_df = result_df.sort(sort_cols)

        return result_df

    @property
    def team_ratings(self) -> dict[str, TeamRatingsResult]:
        result: dict[str, TeamRatingsResult] = {}
        for team_id, rating in self.player_ratings.items():
            result[team_id] = TeamRatingsResult(
                id=team_id,
                offense_rating=rating.offense_rating,
                defense_rating=rating.defense_rating,
                offense_games_played=rating.offense_games_played,
                defense_games_played=rating.defense_games_played,
                offense_confidence_sum=rating.offense_confidence_sum,
                defense_confidence_sum=rating.defense_confidence_sum,
            )
        return result


class StagedTeamPerformanceRatingGenerator(
    TeamPerformanceRatingGenerator,
    StagedPlayerPerformanceRatingGenerator,
):
    """Update team ratings from ordered pre-match and post-match observations.

    This is the team-level form of
    :class:`StagedPlayerPerformanceRatingGenerator`.  It preserves the same
    chronological contract: emit the prediction first, optionally anchor the
    shared team state to a pre-match observation such as a closing market, and
    then apply the post-match performance update.  ``future_transform`` reads
    the fitted state without consuming either observation.

    The team adapter supplies one internal entity per team, so callers use the
    ordinary team-level ``ColumnNames`` or ``GameColumnNames`` contract and do
    not need to synthesize player identifiers.
    """
