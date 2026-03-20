"""Metrics tracker — records dump events and computes operational metrics."""

import time
from odp.models import CellID, MetricsSnapshot


class MetricsTracker:
    def __init__(self) -> None:
        self._filled_cells: list[CellID] = []
        self._total_cells: int = 0
        self._collision_avoidances: int = 0
        self._reassignments: int = 0
        self._first_dump_time: float | None = None
        self._last_dump_time: float | None = None

    def set_total_cells(self, total: int) -> None:
        """Set the total cell count for efficiency calculation."""
        self._total_cells = total

    def record_dump(self, cell_id: CellID) -> None:
        """Record a dump event; track first and last event times for elapsed_seconds."""
        now = time.monotonic()
        if self._first_dump_time is None:
            self._first_dump_time = now
        self._last_dump_time = now
        self._filled_cells.append(cell_id)

    def record_collision_avoidance(self) -> None:
        """Increment the collision avoidance counter."""
        self._collision_avoidances += 1

    def record_reassignment(self) -> None:
        """Increment the reassignment counter."""
        self._reassignments += 1

    def get_snapshot(self) -> MetricsSnapshot:
        """Return a snapshot of current metrics.

        packing_efficiency = (filled_count / total_count) * 100
        elapsed_seconds = time from first to most recent dump event (0 if < 2 events)
        """
        filled_count = len(self._filled_cells)

        if self._total_cells > 0:
            packing_efficiency = (filled_count / self._total_cells) * 100.0
        else:
            packing_efficiency = 0.0

        if (
            self._first_dump_time is not None
            and self._last_dump_time is not None
            and self._last_dump_time > self._first_dump_time
        ):
            elapsed_seconds = self._last_dump_time - self._first_dump_time
        else:
            elapsed_seconds = 0.0

        return MetricsSnapshot(
            packing_efficiency=packing_efficiency,
            elapsed_seconds=elapsed_seconds,
            collision_avoidances=self._collision_avoidances,
            reassignments=self._reassignments,
        )
