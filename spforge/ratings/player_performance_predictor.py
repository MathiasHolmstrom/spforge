import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from spforge.data_structures import (
    MatchPerformance,
    PreMatchPlayerRating,
    PreMatchTeamRating,
)

MATCH_CONTRIBUTION_TO_SUM_VALUE = 1
MODIFIED_RATING_CHANGE_CONSTANT = 1
CERTAIN_SUM = "certain_sum"
INTERCEPT_FEATURE = "intercept"
RATING_DIFFERENCE_FEATURE = "rating_difference"
RATING_DIFF_TEAM_FROM_ENTITY_FEATURE = "rating_diff_team_from_entity"
TEAM_RATING_DIFF_FEATURE = "team_rating_diff"
LEARNED_LINEAR_RATING_FEATURES = [
    INTERCEPT_FEATURE,
    RATING_DIFFERENCE_FEATURE,
    RATING_DIFF_TEAM_FROM_ENTITY_FEATURE,
    TEAM_RATING_DIFF_FEATURE,
]


@dataclass(slots=True)
class PredictedPerformanceSample:
    side: str
    features: dict[str, float]
    prediction: float
    target: float
    weight: float = 1.0


def sigmoid_subtract_half_and_multiply2(value: float, x: float) -> float:
    return (1 / (1 + math.exp(-value / x)) - 0.5) * 2


class PlayerPerformancePredictor(ABC):
    requires_centered_target_mean = True

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        pass

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
    ) -> float:
        if match_performance is None:
            match_performance = MatchPerformance(
                performance_value=None,
                participation_weight=1.0,
                projected_participation_weight=1.0,
            )
        return self.predict_performance(
            player_rating=PreMatchPlayerRating(
                id="",
                rating_value=player_rating_value,
                games_played=0,
                league=None,
                position=None,
                match_performance=match_performance,
            ),
            opponent_team_rating=opponent_team_rating
            or PreMatchTeamRating(id="", players=[], rating_value=opponent_team_rating_value),
            team_rating=team_rating
            or PreMatchTeamRating(id="", players=[], rating_value=team_rating_value),
        )


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class PerformancePredictor(PlayerPerformancePredictor):
    requires_centered_target_mean = False

    def __init__(
        self,
        coefficients_by_side: dict[str, dict[str, float]] | None = None,
        predictor_feature_columns: list[str] | None = None,
        rating_scale: float = 100.0,
        use_sigmoid: bool = True,
    ):
        self.coefficients_by_side = coefficients_by_side
        self.predictor_feature_columns = predictor_feature_columns
        self.rating_scale = rating_scale
        self.use_sigmoid = bool(use_sigmoid)
        if self.rating_scale <= 0:
            raise ValueError("rating_scale must be positive")

    def reset(self):
        pass

    def _coefficients_for_side(self, side: str) -> dict[str, float]:
        coefficients = self.coefficients_by_side or {}
        if side in coefficients:
            return coefficients[side]
        return coefficients.get("default", {INTERCEPT_FEATURE: 0.0})

    def _feature_value(self, coefficients: dict[str, float], feature: str) -> float:
        return float(coefficients.get(feature, 0.0))

    def _linear_score(self, features: dict[str, float], side: str) -> float:
        coefficients = self._coefficients_for_side(side)
        return sum(
            self._feature_value(coefficients, feature) * value
            for feature, value in features.items()
        )

    def prediction_derivative(self, prediction: float) -> float:
        if not self.use_sigmoid:
            return 1.0
        return float(prediction) * (1.0 - float(prediction))

    def build_features(
        self,
        *,
        entity_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        predictor_context: dict[str, float] | None = None,
    ) -> dict[str, float]:
        features = {
            INTERCEPT_FEATURE: 1.0,
            RATING_DIFFERENCE_FEATURE: (
                float(entity_rating_value) - float(opponent_team_rating_value)
            )
            / float(self.rating_scale),
            RATING_DIFF_TEAM_FROM_ENTITY_FEATURE: (
                float(team_rating_value) - float(entity_rating_value)
            )
            / float(self.rating_scale),
            TEAM_RATING_DIFF_FEATURE: (float(team_rating_value) - float(opponent_team_rating_value))
            / float(self.rating_scale),
        }
        for column in self.predictor_feature_columns or []:
            if predictor_context is None or column not in predictor_context:
                raise ValueError(f"predictor feature '{column}' is missing")
            features[column] = float(predictor_context[column])
        return features

    def predict_from_features(self, features: dict[str, float], side: str) -> float:
        score = self._linear_score(features, side)
        return _sigmoid(score) if self.use_sigmoid else float(score)

    def predict_with_features(
        self,
        *,
        entity_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        predictor_context: dict[str, float] | None = None,
        side: str = "offense",
    ) -> tuple[float, dict[str, float]]:
        features = self.build_features(
            entity_rating_value=entity_rating_value,
            opponent_team_rating_value=opponent_team_rating_value,
            team_rating_value=team_rating_value,
            predictor_context=predictor_context,
        )
        return self.predict_from_features(features, side), features

    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        prediction, _ = self.predict_with_features(
            entity_rating_value=player_rating.rating_value,
            opponent_team_rating_value=opponent_team_rating.rating_value,
            team_rating_value=team_rating.rating_value,
            predictor_context=None,
            side="offense",
        )
        return prediction

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
        predictor_context: dict[str, float] | None = None,
        side: str = "offense",
    ) -> float:
        _ = match_performance, opponent_team_rating, team_rating
        prediction, _ = self.predict_with_features(
            entity_rating_value=player_rating_value,
            opponent_team_rating_value=opponent_team_rating_value,
            team_rating_value=team_rating_value,
            predictor_context=predictor_context,
            side=side,
        )
        return prediction

    def update_coefficients(
        self,
        coefficients_by_side: dict[str, dict[str, float]],
    ) -> None:
        self.coefficients_by_side = {
            side: dict(coefficients) for side, coefficients in coefficients_by_side.items()
        }

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        _ = deep
        return {
            "coefficients_by_side": self.coefficients_by_side,
            "predictor_feature_columns": self.predictor_feature_columns,
            "rating_scale": self.rating_scale,
            "use_sigmoid": self.use_sigmoid,
        }

    def set_params(self, **params):
        coefficient_updates: dict[str, dict[str, float]] = {}
        for key, value in list(params.items()):
            if key.startswith("coefficient__"):
                _, side, feature = key.split("__", 2)
                coefficient_updates.setdefault(side, {})[feature] = float(value)
                params.pop(key)

        for key, value in params.items():
            setattr(self, key, value)

        if coefficient_updates:
            coefficients = {
                side: dict(values) for side, values in (self.coefficients_by_side or {}).items()
            }
            for side, updates in coefficient_updates.items():
                coefficients.setdefault(side, {}).update(updates)
            self.coefficients_by_side = coefficients

        return self


LearnedLinearPerformancePredictor = PerformancePredictor


class PlayerRatingNonOpponentPerformancePredictor(PlayerPerformancePredictor):
    def __init__(
        self,
        coef: float = 0.0015,
        last_sample_count: int = 1500,
        min_count_for_historical_average: int = 200,
    ):
        self.coef = coef
        self.last_sample_count = last_sample_count
        self.min_count_for_historical_average = min_count_for_historical_average
        if self.min_count_for_historical_average < 1:
            raise ValueError("min_count_for_historical_average must be positive")
        self._reference_rating: float | None = None

    def reset(self):
        pass

    def _get_reference_rating(self) -> float:
        """Get reference rating from rating generator, or default to 1000."""
        if self._reference_rating is not None:
            return self._reference_rating
        return 1000

    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        historical_average_rating = self._get_reference_rating()

        net_mean_rating_over_historical_average = (
            player_rating.rating_value - historical_average_rating
        )

        value = self.coef * net_mean_rating_over_historical_average
        prediction = (math.exp(value)) / (1 + math.exp(value))

        return prediction

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
    ) -> float:
        historical_average_rating = self._get_reference_rating()
        net_mean_rating_over_historical_average = player_rating_value - historical_average_rating
        value = self.coef * net_mean_rating_over_historical_average
        return math.exp(value) / (1 + math.exp(value))


class RatingPlayerDifferencePerformancePredictor(PlayerPerformancePredictor):
    # TODO: Performance prediction based on team-players sharing time with.
    def __init__(
        self,
        rating_diff_coef: float = 0.005757,
        rating_diff_team_from_entity_coef: float = 0.0,
        team_rating_diff_coef: float = 0.0,
        max_predict_value: float = 1,
        participation_weight_coef: float | None = None,
    ):
        self.rating_diff_coef = rating_diff_coef
        self.rating_diff_team_from_entity_coef = rating_diff_team_from_entity_coef
        self.team_rating_diff_coef = team_rating_diff_coef
        self.max_predict_value = max_predict_value
        self.participation_weight_coef = participation_weight_coef

    def reset(self):
        pass

    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        if player_rating.match_performance.team_players_playing_time and isinstance(
            player_rating.match_performance.team_players_playing_time, dict
        ):
            weight_team_rating = 0
            sum_playing_time = 0
            for team_player in team_rating.players:
                if (
                    str(team_player.id) in player_rating.match_performance.team_players_playing_time
                    or str(team_player.id)
                    in player_rating.match_performance.team_players_playing_time
                ):
                    weight_team_rating += (
                        team_player.rating_value
                        * player_rating.match_performance.team_players_playing_time[
                            str(team_player.id)
                        ]
                    )
                    sum_playing_time += player_rating.match_performance.team_players_playing_time[
                        str(team_player.id)
                    ]

            if sum_playing_time > 0:
                team_rating_value = weight_team_rating / sum_playing_time
            else:
                team_rating_value = team_rating.rating_value

        else:
            team_rating_value = team_rating.rating_value

        if player_rating.match_performance.opponent_players_playing_time and isinstance(
            player_rating.match_performance.opponent_players_playing_time, dict
        ):
            weight_opp_rating = 0
            sum_playing_time = 0
            for opp_player in opponent_team_rating.players:
                if (
                    str(opp_player.id)
                    in player_rating.match_performance.opponent_players_playing_time
                ):
                    weight_opp_rating += (
                        opp_player.rating_value
                        * player_rating.match_performance.opponent_players_playing_time[
                            str(opp_player.id)
                        ]
                    )
                    sum_playing_time += (
                        player_rating.match_performance.opponent_players_playing_time[
                            str(opp_player.id)
                        ]
                    )
            if sum_playing_time > 0:
                opp_rating_value = weight_opp_rating / sum_playing_time
            else:
                opp_rating_value = opponent_team_rating.rating_value

        else:
            opp_rating_value = opponent_team_rating.rating_value

        rating_difference = player_rating.rating_value - opp_rating_value

        rating_diff_team_from_entity = team_rating_value - player_rating.rating_value
        team_rating_diff = team_rating_value - opp_rating_value

        value = (
            self.rating_diff_coef * rating_difference
            + self.rating_diff_team_from_entity_coef * rating_diff_team_from_entity
            + team_rating_diff * self.team_rating_diff_coef
        )

        prediction = (math.exp(value)) / (1 + math.exp(value))

        if prediction > self.max_predict_value:
            return self.max_predict_value
        elif prediction < (1 - self.max_predict_value):
            return 1 - self.max_predict_value

        return prediction

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
    ) -> float:
        if (
            match_performance is not None
            and (
                match_performance.team_players_playing_time
                or match_performance.opponent_players_playing_time
            )
            and opponent_team_rating is not None
            and team_rating is not None
        ):
            return self.predict_performance(
                player_rating=PreMatchPlayerRating(
                    id="",
                    rating_value=player_rating_value,
                    games_played=0,
                    league=None,
                    position=None,
                    match_performance=match_performance,
                ),
                opponent_team_rating=opponent_team_rating,
                team_rating=team_rating,
            )

        rating_difference = player_rating_value - opponent_team_rating_value
        rating_diff_team_from_entity = team_rating_value - player_rating_value
        team_rating_diff = team_rating_value - opponent_team_rating_value

        value = (
            self.rating_diff_coef * rating_difference
            + self.rating_diff_team_from_entity_coef * rating_diff_team_from_entity
            + team_rating_diff * self.team_rating_diff_coef
        )

        prediction = math.exp(value) / (1 + math.exp(value))
        if prediction > self.max_predict_value:
            return self.max_predict_value
        if prediction < (1 - self.max_predict_value):
            return 1 - self.max_predict_value
        return prediction


class LinearRatingDifferencePerformancePredictor(PlayerPerformancePredictor):
    requires_centered_target_mean = False

    def __init__(
        self,
        rating_diff_coef: float = 0.001,
        rating_diff_team_from_entity_coef: float = 0.0,
        team_rating_diff_coef: float = 0.0,
        intercept: float = 0.5,
        min_predict_value: float = 0.0,
        max_predict_value: float = 1.0,
    ):
        self.rating_diff_coef = rating_diff_coef
        self.rating_diff_team_from_entity_coef = rating_diff_team_from_entity_coef
        self.team_rating_diff_coef = team_rating_diff_coef
        self.intercept = intercept
        self.min_predict_value = min_predict_value
        self.max_predict_value = max_predict_value

    def reset(self):
        pass

    def _predict_from_values(
        self,
        *,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
    ) -> float:
        rating_difference = player_rating_value - opponent_team_rating_value
        rating_diff_team_from_entity = team_rating_value - player_rating_value
        team_rating_diff = team_rating_value - opponent_team_rating_value
        prediction = (
            self.intercept
            + self.rating_diff_coef * rating_difference
            + self.rating_diff_team_from_entity_coef * rating_diff_team_from_entity
            + self.team_rating_diff_coef * team_rating_diff
        )
        return float(min(max(prediction, self.min_predict_value), self.max_predict_value))

    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        return self._predict_from_values(
            player_rating_value=player_rating.rating_value,
            opponent_team_rating_value=opponent_team_rating.rating_value,
            team_rating_value=team_rating.rating_value,
        )

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
    ) -> float:
        _ = match_performance, opponent_team_rating, team_rating
        return self._predict_from_values(
            player_rating_value=player_rating_value,
            opponent_team_rating_value=opponent_team_rating_value,
            team_rating_value=team_rating_value,
        )


class RatingMeanPerformancePredictor(PlayerPerformancePredictor):
    def __init__(
        self,
        coef: float = 0.005757,
        max_predict_value: float = 1,
        last_sample_count: int = 1500,
    ):
        self.coef = coef
        self.max_predict_value = max_predict_value
        self.last_sample_count = last_sample_count
        self.sum_ratings: list[float] = []

    def reset(self):
        self.sum_ratings = []

    def predict_performance(
        self,
        player_rating: PreMatchPlayerRating,
        opponent_team_rating: PreMatchTeamRating,
        team_rating: PreMatchTeamRating,
    ) -> float:
        self.sum_ratings.append(player_rating.rating_value)
        start_index = max(0, len(self.sum_ratings) - self.last_sample_count)
        self.sum_ratings = self.sum_ratings[start_index:]
        historical_average_rating = sum(self.sum_ratings) / len(self.sum_ratings)
        net_mean_rating_over_historical_average = (
            player_rating.rating_value * 0.5
            + opponent_team_rating.rating_value * 0.5
            - historical_average_rating
        )

        value = self.coef * net_mean_rating_over_historical_average
        prediction = (math.exp(value)) / (1 + math.exp(value))
        if prediction > self.max_predict_value:
            return self.max_predict_value
        elif prediction < (1 - self.max_predict_value):
            return 1 - self.max_predict_value
        return prediction

    def predict_performance_value(
        self,
        player_rating_value: float,
        opponent_team_rating_value: float,
        team_rating_value: float,
        match_performance: MatchPerformance | None = None,
        opponent_team_rating: PreMatchTeamRating | None = None,
        team_rating: PreMatchTeamRating | None = None,
    ) -> float:
        self.sum_ratings.append(player_rating_value)
        start_index = max(0, len(self.sum_ratings) - self.last_sample_count)
        self.sum_ratings = self.sum_ratings[start_index:]
        historical_average_rating = sum(self.sum_ratings) / len(self.sum_ratings)
        net_mean_rating_over_historical_average = (
            player_rating_value * 0.5 + opponent_team_rating_value * 0.5 - historical_average_rating
        )

        value = self.coef * net_mean_rating_over_historical_average
        prediction = math.exp(value) / (1 + math.exp(value))
        if prediction > self.max_predict_value:
            return self.max_predict_value
        if prediction < (1 - self.max_predict_value):
            return 1 - self.max_predict_value
        return prediction
