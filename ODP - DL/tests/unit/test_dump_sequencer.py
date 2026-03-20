"""Unit tests for the DumpSequencer."""

import pytest
from odp.models import Grid, CellID, CellState, FillStrategy
from odp.planning.dump_sequencer import DumpSequencer


def _make_grid(rows: int = 3, cols: int = 3) -> Grid:
    cells = [[(r, c) for c in range(cols)] for r in range(rows)]
    return Grid(
        rows=rows,
        cols=cols,
        cell_size_m=5.0,
        origin_lat=0.0,
        origin_lon=0.0,
        cells=cells,
        entry_points=[(0, 0)],
    )


def _all_empty(rows: int = 3, cols: int = 3) -> dict[CellID, CellState]:
    return {(r, c): CellState.EMPTY for r in range(rows) for c in range(cols)}


def test_left_to_right_strategy():
    """First returned cell is the top-left EMPTY cell."""
    grid = _make_grid(3, 3)
    sequencer = DumpSequencer(grid, FillStrategy.LEFT_TO_RIGHT)
    snapshot = _all_empty(3, 3)

    result = sequencer.next_cell(snapshot)
    assert result == (0, 0), f"Expected (0, 0), got {result}"


def test_bottom_to_top_strategy():
    """First returned cell is the bottom-left EMPTY cell."""
    grid = _make_grid(3, 3)
    sequencer = DumpSequencer(grid, FillStrategy.BOTTOM_TO_TOP)
    snapshot = _all_empty(3, 3)

    result = sequencer.next_cell(snapshot)
    assert result == (2, 0), f"Expected (2, 0), got {result}"


def test_skips_filled_cells():
    """FILLED cells are never returned."""
    grid = _make_grid(3, 3)
    sequencer = DumpSequencer(grid, FillStrategy.LEFT_TO_RIGHT)
    snapshot = _all_empty(3, 3)

    # Fill the first two cells
    snapshot[(0, 0)] = CellState.FILLED
    snapshot[(0, 1)] = CellState.FILLED

    result = sequencer.next_cell(snapshot)
    assert result == (0, 2), f"Expected (0, 2), got {result}"
    assert snapshot.get(result) == CellState.EMPTY


def test_skips_reserved_cells():
    """RESERVED cells are never returned."""
    grid = _make_grid(2, 2)
    sequencer = DumpSequencer(grid, FillStrategy.LEFT_TO_RIGHT)
    snapshot = {
        (0, 0): CellState.RESERVED,
        (0, 1): CellState.RESERVED,
        (1, 0): CellState.EMPTY,
        (1, 1): CellState.EMPTY,
    }

    result = sequencer.next_cell(snapshot)
    assert result == (1, 0), f"Expected (1, 0), got {result}"


def test_returns_none_when_all_filled():
    """Returns None when all cells are FILLED."""
    grid = _make_grid(2, 2)
    sequencer = DumpSequencer(grid, FillStrategy.LEFT_TO_RIGHT)
    snapshot = {(r, c): CellState.FILLED for r in range(2) for c in range(2)}

    result = sequencer.next_cell(snapshot)
    assert result is None
