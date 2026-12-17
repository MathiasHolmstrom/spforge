from spforge.data_structures import ColumnNames


class LeagueIdentifer2:
    """Kept only so saved rating generators that hold one still load; nothing reads it."""

    def __init__(self, column_names: ColumnNames, matches_back: int = 25):
        self.column_names = column_names
        self.matches_back = matches_back
