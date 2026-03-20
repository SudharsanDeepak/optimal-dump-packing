"""Property-based tests for FleetManager.

Feature: smart-dump-monitoring
"""

import tempfile
import os
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import Grid, CellID, CellState
from odp.grid.state_manager import GridStateManager
from odp.planning.dump_sequencer import DumpSequencer
from odp.planning.connectivity_checker import ConnectivityChecker
from odp.planning.path_planner import PathPlanner
from odp.metrics.tracker import MetricsTracker
from odp.fleet.fleet_manager import FleetManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_5x5_fleet(safe_distance: int = 2) -> FleetManager:
    """Build a FleetManager backed by a fresh 5×5 grid (no persistence)."""
    rows, cols = 5, 5
    cells = [[(r, c) for c in range(cols)] for r in range(rows)]
    entry_points = [(0, 0)]
    grid = Grid(
        rows=rows,
        cols=cols,
        cell_size_m=5.0,
        origin_lat=0.0,
        origin_lon=0.0,
        cells=cells,
        entry_points=entry_points,
    )
    all_cells: list[CellID] = [cell for row in cells for cell in row]
    # Use a temp file so each test gets a clean state
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    os.unlink(tmp.name)  # remove so GridStateManager starts fresh
    state_manager = GridStateManager(all_cells, state_file=tmp.name)
    sequencer = DumpSequencer(grid)
    checker = ConnectivityChecker()
    planner = PathPlanner()
    metrics = MetricsTracker()
    metrics.set_total_cells(rows * cols)
    return FleetManager(
        grid=grid,
        state_manager=state_manager,
        sequencer=sequencer,
        checker=checker,
        planner=planner,
        metrics=metrics,
        safe_distance=safe_distance,
    )


# ---------------------------------------------------------------------------
# Property 12: Assignments are exclusive — no two trucks share a cell
# ---------------------------------------------------------------------------

@given(n_trucks=st.integers(min_value=2, max_value=5))
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_assignment_exclusivity(n_trucks: int) -> None:
    # Feature: smart-dump-monitoring, Property 12: Assignments are exclusive — no two trucks share a cell
    fm = make_5x5_fleet()
    truck_ids = [f"truck_{i}" for i in range(n_trucks)]
    assigned_cells: list[CellID] = []

    for tid in truck_ids:
        cell = fm.request_assignment(tid)
        assigned_cells.append(cell)

    # All assigned cells must be distinct
    assert len(assigned_cells) == len(set(assigned_cells)), (
        "Two trucks were assigned the same cell"
    )

    # Every assigned cell must be RESERVED in the state manager
    snapshot = fm._state_manager.snapshot()
    for cell in assigned_cells:
        assert snapshot[cell] == CellState.RESERVED, (
            f"Cell {cell} should be RESERVED but is {snapshot[cell]}"
        )


# ---------------------------------------------------------------------------
# Property 13: Proximity enforcement pauses lower-priority truck
# ---------------------------------------------------------------------------

@given(
    truck_a=st.text(min_size=1, max_size=4, alphabet="abcdefghijklmnopqrstuvwxyz"),
    truck_b=st.text(min_size=1, max_size=4, alphabet="abcdefghijklmnopqrstuvwxyz"),
    row=st.integers(min_value=0, max_value=4),
    col=st.integers(min_value=0, max_value=4),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_proximity_enforcement(
    truck_a: str, truck_b: str, row: int, col: int
) -> None:
    # Feature: smart-dump-monitoring, Property 13: Proximity enforcement pauses lower-priority truck
    if truck_a == truck_b:
        return  # skip degenerate case

    fm = make_5x5_fleet(safe_distance=2)

    pos_a: CellID = (row, col)
    # Place truck_b adjacent (distance = 1, within safe_distance=2)
    pos_b: CellID = (row, min(col + 1, 4))

    # Assign cells so trucks are "active"
    try:
        fm.request_assignment(truck_a)
        fm.request_assignment(truck_b)
    except RuntimeError:
        return  # not enough cells — skip

    # Report positions for both trucks
    fm.check_proximity(truck_a, pos_a)
    result_b = fm.check_proximity(truck_b, pos_b)

    high_priority = min(truck_a, truck_b)
    low_priority = max(truck_a, truck_b)

    # The lower-priority truck should be paused (returns False)
    if low_priority == truck_b:
        assert result_b is False, (
            f"Lower-priority truck '{truck_b}' should be paused but was not"
        )
    # Collision avoidance counter must have been incremented at least once
    snapshot = fm._metrics.get_snapshot()
    assert snapshot.collision_avoidances >= 1, (
        "Collision avoidance counter was not incremented"
    )


# ---------------------------------------------------------------------------
# Property 14: Deadlock is always resolved
# ---------------------------------------------------------------------------

@given(n_trucks=st.integers(min_value=2, max_value=4))
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_deadlock_resolution(n_trucks: int) -> None:
    # Feature: smart-dump-monitoring, Property 14: Deadlock is always resolved
    fm = make_5x5_fleet(safe_distance=2)
    truck_ids = [f"truck_{i}" for i in range(n_trucks)]

    # Assign cells to all trucks
    assigned: dict[str, CellID] = {}
    for tid in truck_ids:
        try:
            cell = fm.request_assignment(tid)
            assigned[tid] = cell
        except RuntimeError:
            return  # not enough cells — skip

    # Manually set all trucks to paused and give them positions
    with fm._lock:
        for i, tid in enumerate(truck_ids):
            fm._positions[tid] = (i % 5, 0)
        fm._paused = set(truck_ids)

    # Trigger check_proximity for any truck — deadlock should be resolved
    any_truck = truck_ids[0]
    fm.check_proximity(any_truck, fm._positions[any_truck])

    # After the call, not all trucks should still be paused
    with fm._lock:
        all_paused = set(fm._positions.keys()).issubset(fm._paused)

    assert not all_paused, (
        "Deadlock was not resolved — all trucks are still paused"
    )
