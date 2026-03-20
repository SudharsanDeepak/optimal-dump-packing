"""Unit tests for FleetManager.

Feature: smart-dump-monitoring
"""

import tempfile
import os
import pytest

from odp.models import Grid, CellID, CellState
from odp.grid.state_manager import GridStateManager
from odp.planning.dump_sequencer import DumpSequencer
from odp.planning.connectivity_checker import ConnectivityChecker
from odp.planning.path_planner import PathPlanner
from odp.metrics.tracker import MetricsTracker
from odp.fleet.fleet_manager import FleetManager


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def make_fleet(rows: int = 5, cols: int = 5, safe_distance: int = 2) -> FleetManager:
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
    # Use a fresh temp path so GridStateManager starts with all-EMPTY state
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    os.unlink(tmp.name)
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
# Tests
# ---------------------------------------------------------------------------

def test_three_concurrent_trucks_get_distinct_cells() -> None:
    """3 trucks each get a unique RESERVED cell."""
    fm = make_fleet()
    cells = [fm.request_assignment(f"truck_{i}") for i in range(3)]

    # All cells are distinct
    assert len(cells) == len(set(cells)), "Trucks received duplicate cell assignments"

    # All cells are RESERVED
    snapshot = fm._state_manager.snapshot()
    for cell in cells:
        assert snapshot[cell] == CellState.RESERVED, (
            f"Cell {cell} should be RESERVED after assignment"
        )


def test_no_path_triggers_reassignment() -> None:
    """When PathPlanner returns None, report_dump_failed increments reassignment counter."""
    fm = make_fleet()
    truck_id = "truck_0"
    cell = fm.request_assignment(truck_id)

    # Simulate a failed dump (e.g. path planner returned None)
    fm.report_dump_failed(truck_id, cell)

    snapshot = fm._metrics.get_snapshot()
    assert snapshot.reassignments == 1, (
        "Reassignment counter should be 1 after report_dump_failed"
    )
    # Cell should be released
    assert fm._state_manager.get_state(cell) == CellState.EMPTY, (
        "Cell should be EMPTY after report_dump_failed"
    )
    # Truck should no longer have an assignment
    assert truck_id not in fm._assignments


def test_report_dump_complete_marks_filled() -> None:
    """After report_dump_complete, cell state is FILLED."""
    fm = make_fleet()
    truck_id = "truck_0"
    cell = fm.request_assignment(truck_id)

    fm.report_dump_complete(truck_id, cell)

    assert fm._state_manager.get_state(cell) == CellState.FILLED, (
        "Cell should be FILLED after report_dump_complete"
    )
    assert truck_id not in fm._assignments


def test_report_dump_failed_releases_reservation() -> None:
    """After report_dump_failed, cell state is EMPTY."""
    fm = make_fleet()
    truck_id = "truck_0"
    cell = fm.request_assignment(truck_id)

    # Confirm it's RESERVED first
    assert fm._state_manager.get_state(cell) == CellState.RESERVED

    fm.report_dump_failed(truck_id, cell)

    assert fm._state_manager.get_state(cell) == CellState.EMPTY, (
        "Cell should be EMPTY after report_dump_failed"
    )
