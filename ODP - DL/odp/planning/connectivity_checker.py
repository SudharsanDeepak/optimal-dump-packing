"""Connectivity checker — ensures filling a cell won't isolate remaining EMPTY cells."""

from collections import deque
from odp.models import CellID, CellState


class ConnectivityChecker:
    def is_safe_to_fill(
        self,
        cell_id: CellID,
        state_snapshot: dict[CellID, CellState],
        entry_points: list[CellID],
    ) -> bool:
        """Hypothetically mark cell_id as FILLED and check connectivity.

        BFS from entry_points through EMPTY/RESERVED cells.
        Returns True if all EMPTY cells (excluding cell_id) remain reachable.
        Returns False if any EMPTY cell would become unreachable.
        If no EMPTY cells remain after filling cell_id, returns True.

        Note: col 0 (entry corridor) and col 1 (exit corridor) are protected
        by the fleet manager — this checker only validates connectivity.
        """
        hypothetical = dict(state_snapshot)
        hypothetical[cell_id] = CellState.FILLED

        all_cells = set(hypothetical.keys())

        required = {
            c for c, s in hypothetical.items()
            if s == CellState.EMPTY and c != cell_id
        }

        if not required:
            return True

        # BFS from entry points through non-FILLED cells
        visited: set[CellID] = set()
        queue: deque[CellID] = deque()

        for ep in entry_points:
            if ep not in visited:
                visited.add(ep)
                queue.append(ep)

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while queue:
            current = queue.popleft()
            for dr, dc in directions:
                neighbour: CellID = (current[0] + dr, current[1] + dc)
                if neighbour not in all_cells:
                    continue
                if neighbour in visited:
                    continue
                state = hypothetical.get(neighbour)
                if state == CellState.FILLED:
                    continue
                visited.add(neighbour)
                queue.append(neighbour)

        return required.issubset(visited)
