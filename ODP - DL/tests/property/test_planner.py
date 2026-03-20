"""
Property-based tests for the A* path planner.

Feature: smart-dump-monitoring
"""

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import CellID, CellState
from odp.planning.path_planner import PathPlanner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_grid_snapshot(rows: int, cols: int) -> dict[CellID, CellState]:
    return {(r, c): CellState.EMPTY for r in range(rows) for c in range(cols)}


# ---------------------------------------------------------------------------
# Property 15: A* paths never traverse impassable cells
# Validates: Requirements 6.1
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    start_row=st.integers(min_value=0, max_value=4),
    start_col=st.integers(min_value=0, max_value=4),
    goal_row=st.integers(min_value=0, max_value=4),
    goal_col=st.integers(min_value=0, max_value=4),
    filled_mask=st.lists(st.booleans(), min_size=25, max_size=25),
)
def test_p15_path_never_traverses_impassable_cells(
    start_row, start_col, goal_row, goal_col, filled_mask
):
    # Feature: smart-dump-monitoring, Property 15: A* paths never traverse impassable cells
    start: CellID = (start_row, start_col)
    goal: CellID = (goal_row, goal_col)

    # Build state snapshot for a 5x5 grid
    snapshot: dict[CellID, CellState] = {}
    occupied_by_trucks: set[CellID] = set()

    idx = 0
    for r in range(5):
        for c in range(5):
            cell: CellID = (r, c)
            if cell == start or cell == goal:
                snapshot[cell] = CellState.EMPTY
            elif filled_mask[idx]:
                snapshot[cell] = CellState.FILLED
            else:
                snapshot[cell] = CellState.EMPTY
            idx += 1

    planner = PathPlanner()
    path = planner.compute_path(start, goal, snapshot, occupied_by_trucks)

    if path is not None:
        for cell in path:
            assert snapshot.get(cell) != CellState.FILLED, (
                f"Path traverses FILLED cell {cell}"
            )
            assert cell not in occupied_by_trucks, (
                f"Path traverses truck-occupied cell {cell}"
            )
