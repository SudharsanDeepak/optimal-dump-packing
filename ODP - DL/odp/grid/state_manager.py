"""
Grid state manager for tracking cell fill states.

Feature: smart-dump-monitoring
"""

import json
import logging
import os
import threading
from pathlib import Path

from odp.models import CellID, CellState

logger = logging.getLogger(__name__)


class GridStateManager:
    def __init__(self, cells: list[CellID], state_file: str = "grid_state/state.json"):
        self._cells = list(cells)
        self._state_file = state_file
        self._lock = threading.Lock()
        # Initialize all cells to EMPTY
        self._state: dict[CellID, CellState] = {cell: CellState.EMPTY for cell in self._cells}
        # Attempt to load persisted state
        self._load()

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _key(cell_id: CellID) -> str:
        return f"{cell_id[0]},{cell_id[1]}"

    @staticmethod
    def _parse_key(key: str) -> CellID:
        row, col = key.split(",")
        return (int(row), int(col))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load state from file if it exists and is valid."""
        path = Path(self._state_file)
        if not path.exists():
            return
        try:
            with path.open("r", encoding="utf-8") as fh:
                raw: dict = json.load(fh)
            # Validate: every key must correspond to a known cell
            parsed: dict[CellID, CellState] = {}
            for str_key, str_val in raw.items():
                cell_id = self._parse_key(str_key)
                parsed[cell_id] = CellState(str_val)
            # Keys must match exactly
            if set(parsed.keys()) != set(self._cells):
                raise ValueError("Persisted keys don't match registered cells")
            self._state = parsed
        except Exception as exc:  # noqa: BLE001
            logger.warning("GridStateManager: failed to load state from %s (%s). Using in-memory defaults.", self._state_file, exc)

    def _save(self) -> None:
        """Persist current state to file; log warning on failure."""
        try:
            path = Path(self._state_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            serialised = {self._key(cell_id): state.value for cell_id, state in self._state.items()}
            with path.open("w", encoding="utf-8") as fh:
                json.dump(serialised, fh)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GridStateManager: failed to persist state to %s (%s).", self._state_file, exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_state(self, cell_id: CellID) -> CellState:
        with self._lock:
            return self._state[cell_id]

    def set_state(self, cell_id: CellID, state: CellState) -> None:
        with self._lock:
            self._state[cell_id] = state
            self._save()

    def snapshot(self) -> dict[CellID, CellState]:
        with self._lock:
            return dict(self._state)
