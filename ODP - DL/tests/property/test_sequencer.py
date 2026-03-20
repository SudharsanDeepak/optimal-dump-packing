"""
Property-based tests for the dump sequencer.

Feature: smart-dump-monitoring
"""

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import Grid, CellID, CellState, FillStrategy
from odp.planning.dump_sequencer import DumpSequencer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_grid(rows: int = 4, cols: int = 4) -> Grid:
    cells = [[(r, c) for c in range(cols)] for r in range(rows)]
    return Grid(
        rows=rows,
        cols=cols,
        cell_size_m=5.0,
        origin_lat=0.0,
        origin_lon=0.0,
        cells=cells,
        entry_points=[(0, 0)],
    )


# ---------------------------------------------------------------------------
# Property 17: Sequencer never returns a FILLED or RESERVED cell
# Validates: Requirements 5.1
# ---------------------------------------------------------------------------

_STATES = [CellState.EMPTY, CellState.FILLED, CellState.RESERVED]

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    state_values=st.lists(
        st.sampled_from(_STATES),
        min_size=16,
        max_size=16,
    ),
    strategy=st.sampled_from(list(FillStrategy)),
)
def test_p17_sequencer_never_returns_filled_or_reserved(state_values, strategy):
    # Feature: smart-dump-monitoring, Property 17: Sequencer never returns a FILLED or RESERVED cell
    grid = _make_grid(4, 4)
    snapshot: dict[CellID, CellState] = {}
    idx = 0
    for r in range(4):
        for c in range(4):
            snapshot[(r, c)] = state_values[idx]
            idx += 1

    sequencer = DumpSequencer(grid, strategy)
    result = sequencer.next_cell(snapshot)

    if result is not None:
        state = snapshot.get(result, CellState.EMPTY)
        assert state == CellState.EMPTY, (
            f"Sequencer returned cell {result} with state {state}, expected EMPTY"
        )
