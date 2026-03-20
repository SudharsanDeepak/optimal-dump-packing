"""Unit tests for TruckController.

Feature: smart-dump-monitoring
"""

from unittest.mock import MagicMock

from odp.models import InferenceResult, CellID
from odp.fleet.truck_controller import TruckController


FIXED_CELL: CellID = (1, 2)


def _make_controller(
    request_side_effect,
    predict_return_value,
) -> TruckController:
    """Build a TruckController with mocked FleetManager and InferenceEngine."""
    fleet_manager = MagicMock()
    fleet_manager.request_assignment.side_effect = request_side_effect
    fleet_manager.check_proximity.return_value = True
    fleet_manager._grid.entry_points = [(0, 0)]
    fleet_manager._planner.compute_path.return_value = []
    fleet_manager._state_manager.snapshot.return_value = {}

    inference_engine = MagicMock()
    inference_engine.predict.return_value = predict_return_value

    gps_mapper = MagicMock()

    return TruckController(
        truck_id="truck-test",
        fleet_manager=fleet_manager,
        inference_engine=inference_engine,
        gps_mapper=gps_mapper,
        step_delay=0,
        dump_duration=0,
        exit_duration=0,
        reload_min=0,
        reload_max=0,
    )


def test_image_captured_on_arrival():
    """Verify InferenceEngine.predict is called when truck arrives at a cell.

    Req 10.1: Image is captured on arrival at the assigned cell.
    """
    # request_assignment returns the cell on first call, then raises to stop the loop
    call_count = [0]

    def request_side_effect(truck_id):
        call_count[0] += 1
        if call_count[0] == 1:
            return FIXED_CELL
        raise RuntimeError("No cells available")

    predict_result = InferenceResult(
        label="EMPTY",
        confidence=0.9,
        needs_recapture=False,
    )

    controller = _make_controller(request_side_effect, predict_result)
    controller.run()

    assert controller._inference_engine.predict.call_count >= 1, (
        "InferenceEngine.predict should be called at least once when truck arrives at a cell"
    )
