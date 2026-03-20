"""A* path planner for navigating trucks through the dump grid."""

import heapq
from odp.models import CellID, CellState


class PathPlanner:
    def compute_path(
        self,
        start: CellID,
        goal: CellID,
        state_snapshot: dict[CellID, CellState],
        occupied_by_trucks: set[CellID],
    ) -> list[CellID] | None:
        """A* on a grid; 4-directional movement (up/down/left/right).

        Impassable: cells with CellState.FILLED or cells in occupied_by_trucks.
        start and goal are always passable regardless of state.
        Returns list of CellIDs from start to goal (inclusive), or None if no path.
        """
        def heuristic(a: CellID, b: CellID) -> int:
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        def is_passable(cell: CellID) -> bool:
            if cell == start or cell == goal:
                return True
            if state_snapshot.get(cell) == CellState.FILLED:
                return False
            if cell in occupied_by_trucks:
                return False
            return True

        # Determine valid neighbours from the state_snapshot keys
        all_cells = set(state_snapshot.keys())
        # Also include start and goal even if not in snapshot
        all_cells.add(start)
        all_cells.add(goal)

        open_heap: list[tuple[int, CellID]] = []
        heapq.heappush(open_heap, (0, start))

        came_from: dict[CellID, CellID] = {}
        g_score: dict[CellID, int] = {start: 0}
        f_score: dict[CellID, int] = {start: heuristic(start, goal)}

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while open_heap:
            _, current = heapq.heappop(open_heap)

            if current == goal:
                # Reconstruct path
                path = []
                node = current
                while node in came_from:
                    path.append(node)
                    node = came_from[node]
                path.append(start)
                path.reverse()
                return path

            for dr, dc in directions:
                neighbour: CellID = (current[0] + dr, current[1] + dc)
                if neighbour not in all_cells:
                    continue
                if not is_passable(neighbour):
                    continue

                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(neighbour, float("inf")):
                    came_from[neighbour] = current
                    g_score[neighbour] = tentative_g
                    f_score[neighbour] = tentative_g + heuristic(neighbour, goal)
                    heapq.heappush(open_heap, (f_score[neighbour], neighbour))

        return None
