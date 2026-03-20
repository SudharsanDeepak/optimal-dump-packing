"""Unit tests for the ODP dashboard Flask app.

Feature: smart-dump-monitoring
"""

from unittest.mock import MagicMock

from odp.models import MetricsSnapshot, TruckState, CellState
from odp.dashboard.app import create_app


def _make_mocks():
    """Return (state_manager, metrics_tracker, fleet_manager) mocks with sensible defaults."""
    state_manager = MagicMock()
    state_manager.snapshot.return_value = {(0, 0): CellState.EMPTY, (0, 1): CellState.FILLED}

    metrics_tracker = MagicMock()
    metrics_tracker.get_snapshot.return_value = MetricsSnapshot(
        packing_efficiency=50.0,
        elapsed_seconds=10.0,
        collision_avoidances=2,
        reassignments=1,
    )

    fleet_manager = MagicMock()
    fleet_manager.get_truck_states.return_value = [
        TruckState(truck_id="T1", current_cell=(0, 0), assigned_cell=(0, 1), status="MOVING"),
    ]

    return state_manager, metrics_tracker, fleet_manager


def _client(refresh_interval=1):
    sm, mt, fm = _make_mocks()
    app = create_app(sm, mt, fm, refresh_interval=refresh_interval)
    app.config["TESTING"] = True
    return app.test_client(), app


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------

def test_app_responds_to_http():
    """App starts and GET /api/metrics returns 200."""
    client, _ = _client()
    response = client.get("/api/metrics")
    assert response.status_code == 200


def test_refresh_interval_configurable():
    """REFRESH_INTERVAL config matches the value passed to create_app."""
    for interval in [1, 5, 30]:
        _, app = _client(refresh_interval=interval)
        assert app.config["REFRESH_INTERVAL"] == interval


def test_grid_endpoint_returns_json():
    """GET /api/grid returns 200 with a JSON object."""
    client, _ = _client()
    response = client.get("/api/grid")
    assert response.status_code == 200
    data = response.get_json()
    assert isinstance(data, dict)


def test_trucks_endpoint_returns_list():
    """GET /api/trucks returns 200 with a JSON list."""
    client, _ = _client()
    response = client.get("/api/trucks")
    assert response.status_code == 200
    data = response.get_json()
    assert isinstance(data, list)
