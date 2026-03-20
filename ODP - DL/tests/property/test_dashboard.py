# Feature: smart-dump-monitoring, Property 19: Metrics API response contains all required fields

from unittest.mock import MagicMock

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.metrics.tracker import MetricsTracker
from odp.dashboard.app import create_app


def _make_app(metrics_tracker: MetricsTracker) -> object:
    """Build a Flask test client with minimal mocked dependencies."""
    state_manager = MagicMock()
    state_manager.snapshot.return_value = {}

    fleet_manager = MagicMock()
    fleet_manager.get_truck_states.return_value = []

    app = create_app(state_manager, metrics_tracker, fleet_manager, refresh_interval=1)
    app.config["TESTING"] = True
    return app.test_client()


@given(
    filled_count=st.integers(min_value=0, max_value=50),
    total_count=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_metrics_api_contains_required_fields(filled_count, total_count):
    """**Validates: Requirements 13.4**

    For any call to GET /api/metrics, the JSON response should contain
    packing_efficiency, elapsed_seconds, collision_avoidances, and reassignments
    fields with numeric values.
    """
    tracker = MetricsTracker()
    tracker.set_total_cells(total_count)

    # Record filled_count dumps using dummy cell IDs
    for i in range(filled_count):
        tracker.record_dump((0, i))

    client = _make_app(tracker)
    response = client.get("/api/metrics")

    assert response.status_code == 200

    data = response.get_json()
    assert data is not None

    required_fields = ["packing_efficiency", "elapsed_seconds", "collision_avoidances", "reassignments"]
    for field in required_fields:
        assert field in data, f"Missing field: {field}"
        assert isinstance(data[field], (int, float)), (
            f"Field '{field}' should be numeric, got {type(data[field])}"
        )
