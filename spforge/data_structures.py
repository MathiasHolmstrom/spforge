from dataclasses import dataclass


@dataclass
class ColumnNames:
    team_id: str
    match_id: str
    start_date: str
    player_id: str | None = None
    league: str | None = None
    position: str | None = None
    participation_weight: str | None = None
    projected_participation_weight: str | None = None
    defense_participation_weight: str | None = None
    projected_defense_participation_weight: str | None = None
    update_match_id: str | None = None
    parent_team_id: str | None = None
    team_players_playing_time: str | None = None
    opponent_players_playing_time: str | None = None
    other_values: list[str] | None = None
    # Explicit start rating group: a new entity starts from the active
    # entities of its group (combined with ``league`` when declared). Unset,
    # ``position`` keeps that role, so existing configurations are unchanged.
    start_rating_group: str | None = None

    def __post_init__(self):
        if self.update_match_id is None:
            self.update_match_id = self.match_id

        if self.parent_team_id is None:
            self.parent_team_id = self.team_id

        if self.update_match_id != self.match_id and self.parent_team_id is None:
            raise ValueError(
                "rating_update_team_id must be passed if rating_update_match_id is passed"
            )

        if self.parent_team_id != self.team_id and self.update_match_id is None:
            raise ValueError(
                "rating_update_match_id must be passed if rating_update_team_id is passed"
            )


@dataclass
class RatingState:
    """Generic rating state (works for players or teams)."""

    id: str
    rating_value: float
    confidence_sum: float = 0.0
    games_played: float = 0.0
    last_match_day_number: int | None = None
    most_recent_group_id: str | None = None  # e.g. team_id for players, league, etc.
    prev_rating_changes: list[float] = None


@dataclass
class PlayerRating(RatingState):
    most_recent_team_id: str | None = None


@dataclass
class PlayerRatingsResult:
    """Combined offense and defense ratings for a player."""

    id: str
    offense_rating: float
    defense_rating: float
    offense_games_played: float = 0.0
    defense_games_played: float = 0.0
    offense_confidence_sum: float = 0.0
    defense_confidence_sum: float = 0.0
    offense_last_match_day_number: int | None = None
    defense_last_match_day_number: int | None = None
    most_recent_team_id: str | None = None
