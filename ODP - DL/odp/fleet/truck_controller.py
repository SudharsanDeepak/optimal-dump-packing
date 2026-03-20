"""
Truck controller — realistic one-way traffic dump-site simulation.

Traffic rules:
  - Col 0  = ENTRY corridor  (trucks travel DOWN to their target row)
  - Col 1  = EXIT  corridor  (trucks travel UP  back to the top after dumping)
  - Trucks enter at (0, 0), travel down col 0 to (target_row, 0),
    then move right along the row to the target cell.
  - After dumping, trucks move left back to (target_row, 1),
    travel up col 1 to (0, 1), then exit off-grid.
  - This eliminates head-on collisions in the access corridor.

Lifecycle per trip:
  OFFSITE → ENTERING → MOVING → DUMPING → EXITING → OFFSITE → repeat

Feature: smart-dump-monitoring
"""

import logging
import random
import time

from odp.models import CellID, CellState
from odp.fleet.fleet_manager import FleetManager
from odp.inference.engine import InferenceEngine
from odp.grid.gps_mapper import GPSGridMapper

logger = logging.getLogger(__name__)

# Fixed gate positions (col 0 = entry, col 1 = exit)
ENTRY_COL = 0
EXIT_COL  = 1
GATE_ROW  = 0   # top of the grid


class TruckController:
    def __init__(
        self,
        truck_id: str,
        fleet_manager: FleetManager,
        inference_engine: InferenceEngine,
        gps_mapper: GPSGridMapper,
        step_delay: float = 0.12,
        dump_duration: float = 1.5,
        exit_duration: float = 0.4,
        reload_min: float = 4.0,
        reload_max: float = 10.0,
    ) -> None:
        self._id   = truck_id
        self._fm   = fleet_manager
        self._ie   = inference_engine
        self._gps  = gps_mapper
        self._step = step_delay
        self._dump = dump_duration
        self._exit = exit_duration
        self._rmin = reload_min
        self._rmax = reload_max

        self._pos: CellID | None = None
        self._trail: list[CellID] = []
        self._MAX_TRAIL = 50
        self._phase = "OFFSITE"
        # Expose inference engine under the name tests expect
        self._inference_engine = inference_engine

    # ── Main loop ──────────────────────────────────────────────────────
    def run(self) -> None:
        while True:
            # 1. Request a cell assignment
            try:
                cell_id = self._fm.request_assignment(self._id)
            except RuntimeError:
                self._publish(None, "OFFSITE")
                break

            target_row, target_col = cell_id

            # 2. ENTERING — appear at gate (0, ENTRY_COL)
            gate_in: CellID = (GATE_ROW, ENTRY_COL)
            self._pos = gate_in
            self._trail.clear()
            self._push(gate_in)
            self._publish(gate_in, "ENTERING")
            time.sleep(self._step * 2)

            # 3. Travel DOWN col 0 to target row
            self._phase = "MOVING"
            self._walk_column(ENTRY_COL, GATE_ROW, target_row)

            # 4. Travel RIGHT along target row to target cell
            self._walk_row(target_row, ENTRY_COL, target_col)

            # 5. DUMPING — pause at cell
            self._publish(cell_id, "DUMPING")
            time.sleep(self._dump)

            success = self._classify_and_dump(cell_id)
            if not success:
                self._fm.report_dump_failed(self._id, cell_id)

            # 6. EXITING — travel LEFT back to exit col
            self._phase = "EXITING"
            exit_col_actual = min(EXIT_COL, target_col)  # don't go past col 0
            self._walk_row(target_row, target_col, exit_col_actual)

            # 7. Travel UP exit col back to gate row
            gate_out: CellID = (GATE_ROW, exit_col_actual)
            self._walk_column(exit_col_actual, target_row, GATE_ROW)

            # 8. Off-grid
            self._publish(gate_out, "EXITING")
            time.sleep(self._exit)
            self._publish(None, "OFFSITE")

            # 9. OFFSITE reload
            delay = random.uniform(self._rmin, self._rmax)
            logger.debug("%s reloading %.1fs", self._id, delay)
            time.sleep(delay)

        logger.info("%s done — no more cells.", self._id)

    # ── Movement helpers ───────────────────────────────────────────────
    def _walk_column(self, col: int, from_row: int, to_row: int) -> None:
        """Walk straight down or up a column."""
        step = 1 if to_row >= from_row else -1
        for r in range(from_row, to_row + step, step):
            self._move_to((r, col))

    def _walk_row(self, row: int, from_col: int, to_col: int) -> None:
        """Walk straight left or right along a row."""
        step = 1 if to_col >= from_col else -1
        for c in range(from_col, to_col + step, step):
            self._move_to((row, c))

    def _move_to(self, cell: CellID) -> None:
        """Move to a single cell with proximity check and step delay."""
        self._pos = cell
        self._push(cell)
        self._publish(cell, self._phase)
        # Proximity hold — wait if too close to another truck
        while not self._fm.check_proximity(self._id, cell):
            time.sleep(0.05)
        time.sleep(self._step)

    def _push(self, cell: CellID) -> None:
        self._trail.append(cell)
        if len(self._trail) > self._MAX_TRAIL:
            self._trail.pop(0)

    def _publish(self, pos: CellID | None, phase: str) -> None:
        self._phase = phase
        self._fm.update_truck_trail(self._id, pos, list(self._trail), phase=phase)

    # ── Inference ─────────────────────────────────────────────────────
    def _classify_and_dump(self, cell_id: CellID) -> bool:
        path = f"images/cell_{cell_id[0]}_{cell_id[1]}.jpg"
        for attempt in range(3):
            try:
                result = self._inference_engine.predict(path)
            except FileNotFoundError:
                logger.warning("Image missing %s attempt %d", cell_id, attempt + 1)
                continue
            if result.label == "EMPTY":
                self._fm.report_dump_complete(self._id, cell_id)
                return True
            return False
        return False
