"""Fleet manager — coordinates multiple dump trucks on the grid.

Feature: smart-dump-monitoring
"""

import threading
from odp.models import Grid, CellID, CellState, TruckState
from odp.grid.state_manager import GridStateManager
from odp.planning.dump_sequencer import DumpSequencer
from odp.planning.connectivity_checker import ConnectivityChecker
from odp.planning.path_planner import PathPlanner
from odp.metrics.tracker import MetricsTracker


class FleetManager:
    def __init__(
        self,
        grid: Grid,
        state_manager: GridStateManager,
        sequencer: DumpSequencer,
        checker: ConnectivityChecker,
        planner: PathPlanner,
        metrics: MetricsTracker,
        safe_distance: int = 2,
    ) -> None:
        self._grid = grid
        self._state_manager = state_manager
        self._sequencer = sequencer
        self._checker = checker
        self._planner = planner
        self._metrics = metrics
        self._safe_distance = safe_distance

        self._lock = threading.Lock()
        self._assignments: dict[str, CellID] = {}   # truck_id -> assigned cell
        self._positions: dict[str, CellID] = {}     # truck_id -> current position
        self._paused: set[str] = set()              # truck IDs currently paused
        self._trails: dict[str, list[CellID]] = {}  # truck_id -> recent path steps
        self._phases: dict[str, str] = {}           # truck_id -> lifecycle phase

    # ------------------------------------------------------------------
    # Assignment
    # ------------------------------------------------------------------

    def request_assignment(self, truck_id: str) -> CellID:
        """Assign the next safe EMPTY cell to truck_id.

        Raises RuntimeError if no cell is available.
        """
        with self._lock:
            # Cells already reserved by other trucks must not be double-assigned
            already_assigned: set[CellID] = set(self._assignments.values())

            snapshot = self._state_manager.snapshot()

            # Try cells in sequencer order until we find a safe one
            # We temporarily mark already-assigned cells as RESERVED in the
            # snapshot so the sequencer skips them.
            working_snapshot = dict(snapshot)
            for cell in already_assigned:
                working_snapshot[cell] = CellState.RESERVED

            while True:
                cell_id = self._sequencer.next_cell(working_snapshot)
                if cell_id is None:
                    raise RuntimeError(
                        f"No EMPTY cell available for truck '{truck_id}'"
                    )

                # Never assign corridor cells (col 0 = entry, col 1 = exit)
                if cell_id[1] <= 1:
                    working_snapshot[cell_id] = CellState.RESERVED
                    continue

                # Connectivity check uses the real snapshot
                if self._checker.is_safe_to_fill(
                    cell_id, snapshot, self._grid.entry_points
                ):
                    # Reserve in state manager
                    self._state_manager.set_state(cell_id, CellState.RESERVED)
                    self._assignments[truck_id] = cell_id
                    return cell_id

                # Cell is not safe — skip it in the working snapshot
                working_snapshot[cell_id] = CellState.RESERVED

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report_dump_complete(self, truck_id: str, cell_id: CellID) -> None:
        """Mark cell as FILLED and record the dump event."""
        with self._lock:
            self._state_manager.set_state(cell_id, CellState.FILLED)
            self._metrics.record_dump(cell_id)
            self._assignments.pop(truck_id, None)

    def report_dump_failed(self, truck_id: str, cell_id: CellID) -> None:
        """Release the reservation and increment the reassignment counter."""
        with self._lock:
            self._state_manager.set_state(cell_id, CellState.EMPTY)
            self._metrics.record_reassignment()
            self._assignments.pop(truck_id, None)

    # ------------------------------------------------------------------
    # Trail tracking
    # ------------------------------------------------------------------

    def update_truck_trail(self, truck_id: str, position: CellID | None, trail: list[CellID], phase: str = "MOVING") -> None:
        """Update truck position, path trail, and lifecycle phase."""
        with self._lock:
            if position is not None:
                self._positions[truck_id] = position
            elif truck_id in self._positions:
                del self._positions[truck_id]
            self._trails[truck_id] = trail
            self._phases[truck_id] = phase

    # ------------------------------------------------------------------
    # Proximity / deadlock
    # ------------------------------------------------------------------

    def check_proximity(self, truck_id: str, position: CellID) -> bool:
        """Update truck position and enforce safe-distance policy.

        Returns True if this truck should proceed, False if it should wait.
        Detects and resolves deadlocks automatically.
        """
        with self._lock:
            self._positions[truck_id] = position

            # --- Pause trucks that are too close ---
            for other_id, other_pos in self._positions.items():
                if other_id == truck_id:
                    continue
                dist = abs(position[0] - other_pos[0]) + abs(position[1] - other_pos[1])
                if dist <= self._safe_distance:
                    # Lower string = higher priority
                    if truck_id < other_id:
                        # This truck has higher priority — pause the other
                        if other_id not in self._paused:
                            self._paused.add(other_id)
                            self._metrics.record_collision_avoidance()
                    else:
                        # This truck has lower priority — pause it
                        if truck_id not in self._paused:
                            self._paused.add(truck_id)
                            self._metrics.record_collision_avoidance()

            # --- Unpause trucks that have moved far enough apart ---
            to_unpause: set[str] = set()
            for paused_id in self._paused:
                paused_pos = self._positions.get(paused_id)
                if paused_pos is None:
                    to_unpause.add(paused_id)
                    continue
                # Check distance to every other known truck
                safe = True
                for other_id, other_pos in self._positions.items():
                    if other_id == paused_id:
                        continue
                    dist = abs(paused_pos[0] - other_pos[0]) + abs(paused_pos[1] - other_pos[1])
                    if dist <= self._safe_distance:
                        safe = False
                        break
                if safe:
                    to_unpause.add(paused_id)
            self._paused -= to_unpause

            # --- Deadlock detection: all known trucks are paused ---
            all_truck_ids = set(self._positions.keys())
            if all_truck_ids and all_truck_ids.issubset(self._paused):
                self._resolve_deadlock()

            return truck_id not in self._paused

    def _resolve_deadlock(self) -> None:
        """Force-reassign the lowest-priority truck to break the deadlock.

        Must be called while holding self._lock.
        """
        all_truck_ids = sorted(self._positions.keys())
        if not all_truck_ids:
            return

        # Lowest priority = last in sorted order
        victim = all_truck_ids[-1]
        self._paused.discard(victim)

        # Release the victim's current assignment if any
        cell_id = self._assignments.get(victim)
        if cell_id is not None:
            # Release without holding the lock again (we already hold it)
            self._state_manager.set_state(cell_id, CellState.EMPTY)
            self._metrics.record_reassignment()
            self._assignments.pop(victim, None)

        # Request a new assignment for the victim (lock already held — inline logic)
        already_assigned: set[CellID] = set(self._assignments.values())
        snapshot = self._state_manager.snapshot()
        working_snapshot = dict(snapshot)
        for cell in already_assigned:
            working_snapshot[cell] = CellState.RESERVED

        while True:
            new_cell = self._sequencer.next_cell(working_snapshot)
            if new_cell is None:
                # No cell available — leave victim unassigned
                break
            # Never assign corridor cells
            if new_cell[1] <= 1:
                working_snapshot[new_cell] = CellState.RESERVED
                continue
            if self._checker.is_safe_to_fill(
                new_cell, snapshot, self._grid.entry_points
            ):
                self._state_manager.set_state(new_cell, CellState.RESERVED)
                self._assignments[victim] = new_cell
                break
            working_snapshot[new_cell] = CellState.RESERVED

    # ------------------------------------------------------------------
    # State query
    # ------------------------------------------------------------------

    def get_truck_states(self) -> list[TruckState]:
        """Return a TruckState snapshot for every known truck."""
        with self._lock:
            truck_ids = set(self._assignments) | set(self._positions) | set(self._phases)
            states: list[TruckState] = []
            for tid in sorted(truck_ids):
                assigned = self._assignments.get(tid)
                position = self._positions.get(tid)
                trail = list(self._trails.get(tid, []))
                phase = self._phases.get(tid, "OFFSITE")

                if phase == "OFFSITE":
                    status = "OFFSITE"
                elif phase == "ENTERING":
                    status = "ENTERING"
                elif phase == "DUMPING":
                    status = "DUMPING"
                elif phase == "EXITING":
                    status = "EXITING"
                elif tid in self._paused:
                    status = "WAITING"
                else:
                    status = "MOVING"

                states.append(
                    TruckState(
                        truck_id=tid,
                        current_cell=position,
                        assigned_cell=assigned,
                        status=status,
                        trail=trail,
                        phase=phase,
                    )
                )
            return states
