"""Dump sequencer — picks the next cell to fill based on a fill strategy."""

from odp.models import Grid, CellID, CellState, FillStrategy


class DumpSequencer:
    def __init__(self, grid: Grid, strategy: FillStrategy = FillStrategy.FAR_TO_NEAR):
        self._grid = grid
        self._strategy = strategy

    def next_cell(self, state_snapshot: dict[CellID, CellState]) -> CellID | None:
        """Return the next EMPTY cell according to the fill strategy, or None.

        LEFT_TO_RIGHT : rows top-to-bottom, cols left-to-right.
        BOTTOM_TO_TOP : rows bottom-to-top, cols left-to-right.
        FAR_TO_NEAR   : rows bottom-to-top, cols right-to-left.
                        Trucks fill the far/deep end first so that entering
                        trucks never have to pass over filled cells and exiting
                        trucks always have a clear path back up col 1.
        """
        rows = self._grid.cells  # list[list[CellID]]

        if self._strategy == FillStrategy.LEFT_TO_RIGHT:
            ordered: list[list[CellID]] = rows
            reverse_cols = False
        elif self._strategy == FillStrategy.BOTTOM_TO_TOP:
            ordered = list(reversed(rows))
            reverse_cols = False
        else:  # FAR_TO_NEAR — bottom row first, rightmost col first
            ordered = list(reversed(rows))
            reverse_cols = True

        for row in ordered:
            cells_in_row = list(reversed(row)) if reverse_cols else row
            for cell_id in cells_in_row:
                state = state_snapshot.get(cell_id, CellState.EMPTY)
                if state == CellState.EMPTY:
                    return cell_id

        return None
