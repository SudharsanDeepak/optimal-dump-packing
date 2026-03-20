"""
Property-based tests for the connectivity checker.

Feature: smart-dump-monitoring
"""

from collections import deque

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import CellID, CellState
from odp.planning.connectivity_checker import ConnectivityChecker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bfs_reachable(
    start_cells: list[CellID],
    snapshot: dict[CellID, CellState],
) -> set[CellID]:
    """BFS from start_cells through EMPTY/RESERVED cells."""
    visited: set[CellID] = set()
    queue: deque[CellID] = deque()
    for s in start_cells:
        if s not in visited:
            visited.add(s)
            queue.append(s)

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    all_cells = set(snapshot.keys())

    while queue:
        current = queue.popleft()
        for dr, dc in directions:
            nb: CellID = (current[0] + dr, current[1] + dc)
            if nb not in all_cells or nb in visited:
                continue
            if snapshot.get(nb) == CellState.FILLED:
                continue
            visited.add(nb)
            queue.append(nb)

    return visited


# ---------------------------------------------------------------------------
# Property 18: Connectivity is preserved after every fill assignment
# Validates: Requirements 5.2
# ---------------------------------------------------------------------------

_STATES = [CellState.EMPTY, CellState.FILLED, CellState.RESERVED]

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    state_values=st.lists(
        st.sampled_from(_STATES),
        min_size=16,
        max_size=16,
    ),
    fill_row=st.integers(min_value=0, max_value=3),
    fill_col=st.integers(min_value=0, max_value=3),
)
def test_p18_connectivity_preserved_after_fill(state_values, fill_row, fill_col):
    # Feature: smart-dump-monitoring, Property 18: Connectivity is preserved after every fill assignment
    snapshot: dict[CellID, CellState] = {}
    idx = 0
    for r in range(4):
        for c in range(4):
            snapshot[(r, c)] = state_values[idx]
            idx += 1

    cell_to_fill: CellID = (fill_row, fill_col)
    entry_points: list[CellID] = [(0, 0)]

    checker = ConnectivityChecker()
    result = checker.is_safe_to_fill(cell_to_fill, snapshot, entry_points)

    # Build hypothetical snapshot
    hypothetical = dict(snapshot)
    hypothetical[cell_to_fill] = CellState.FILLED

    # All EMPTY cells excluding cell_to_fill that must remain reachable
    required = {
        c for c, s in hypothetical.items()
        if s == CellState.EMPTY and c != cell_to_fill
    }

    reachable = _bfs_reachable(entry_points, hypothetical)

    if result:
        # Checker says safe: all required cells must be reachable
        unreachable = required - reachable
        assert not unreachable, (
            f"is_safe_to_fill returned True but cells {unreachable} are unreachable"
        )
    else:
        # Checker says unsafe: at least one required cell must be unreachable
        unreachable = required - reachable
        assert unreachable, (
            f"is_safe_to_fill returned False but all cells are reachable"
        )
