# Feature: smart-dump-monitoring, Property 16: Dump action only executes on confirmed EMPTY cells

from unittest.mock import MagicMock, patch
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import InferenceResult, CellID
from odp.fleet.truck_controller import TruckController


FIXED_CELL: CellID = (0, 0)


def _make_controller(mock_predict, mock_request, mock_complete, mock_failed):
    """Build a TruckController with fully mocked dependencies."""
    fleet_manager = MagicMock()
    fleet_manager.request_assignment.side_effect = mock_request
    fleet_manager.report_dump_complete.side_effect = mock_complete
    fleet_manager.report_dump_failed.side_effect = mock_failed
    fleet_manager.check_proximity.return_value = True
    fleet_manager._grid.entry_points = [(0, 0)]

    # Planner returns an empty path so we skip movement
    fleet_manager._planner.compute_path.return_value = []
    fleet_manager._state_manager.snapshot.return_value = {}

    inference_engine = MagicMock()
    inference_engine.predict.side_effect = mock_predict

    gps_mapper = MagicMock()

    return TruckController(
        truck_id="truck-0",
        fleet_manager=fleet_manager,
        inference_engine=inference_engine,
        gps_mapper=gps_mapper,
        step_delay=0,
        dump_duration=0,
        exit_duration=0,
        reload_min=0,
        reload_max=0,
    )


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    label=st.sampled_from(["EMPTY", "FILLED"]),
    confidence=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_dump_only_on_confirmed_empty(label: str, confidence: float):
    """
    **Validates: Requirements 10.2, 10.3**

    Property 16: Dump action only executes on EMPTY cells.

    - If label=="EMPTY" → report_dump_complete is called (needs_recapture is advisory).
    - If label=="FILLED" → report_dump_failed is called.
    """
    needs_recapture = confidence < 0.80
    result = InferenceResult(
        label=label,
        confidence=confidence,
        needs_recapture=needs_recapture,
    )

    complete_calls = []
    failed_calls = []

    call_count = [0]

    def mock_request(truck_id):
        call_count[0] += 1
        if call_count[0] == 1:
            return FIXED_CELL
        raise RuntimeError("No cells available")

    def mock_predict(image_path):
        return result

    def mock_complete(truck_id, cell_id):
        complete_calls.append(cell_id)

    def mock_failed(truck_id, cell_id):
        failed_calls.append(cell_id)

    controller = _make_controller(mock_predict, mock_request, mock_complete, mock_failed)
    controller.run()

    should_dump = (label == "EMPTY")

    if should_dump:
        assert len(complete_calls) == 1, (
            f"Expected report_dump_complete for label={label!r}, confidence={confidence}"
        )
        assert len(failed_calls) == 0
    else:
        assert len(failed_calls) == 1, (
            f"Expected report_dump_failed for label={label!r}, confidence={confidence}"
        )
        assert len(complete_calls) == 0
