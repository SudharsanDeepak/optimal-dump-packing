"""
Property-based tests for the metrics tracker.

Feature: smart-dump-monitoring
"""

import time

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from odp.models import CellID
from odp.metrics.tracker import MetricsTracker


# ---------------------------------------------------------------------------
# Property 20: Packing efficiency is correctly computed
# Validates: Requirements 7.1
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    counts=st.integers(min_value=1, max_value=100).flatmap(
        lambda total: st.tuples(
            st.integers(min_value=0, max_value=total),
            st.just(total),
        )
    )
)
def test_p20_packing_efficiency_formula(counts):
    # Feature: smart-dump-monitoring, Property 20: Packing efficiency is correctly computed
    filled_count, total_count = counts

    tracker = MetricsTracker()
    tracker.set_total_cells(total_count)

    for i in range(filled_count):
        tracker.record_dump((0, i))

    snapshot = tracker.get_snapshot()
    expected = (filled_count / total_count) * 100.0

    assert abs(snapshot.packing_efficiency - expected) < 0.01, (
        f"Expected efficiency {expected}, got {snapshot.packing_efficiency}"
    )


# ---------------------------------------------------------------------------
# Property 21: Elapsed time is monotonically increasing
# Validates: Requirements 7.2
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n_dumps=st.integers(min_value=2, max_value=10))
def test_p21_elapsed_time_monotonically_increasing(n_dumps):
    # Feature: smart-dump-monitoring, Property 21: Elapsed time is monotonically increasing
    tracker = MetricsTracker()
    tracker.set_total_cells(n_dumps)

    elapsed_values: list[float] = []

    for i in range(n_dumps):
        tracker.record_dump((0, i))
        time.sleep(0.001)  # small sleep to ensure monotonic increase
        snapshot = tracker.get_snapshot()
        elapsed_values.append(snapshot.elapsed_seconds)

    for i in range(1, len(elapsed_values)):
        assert elapsed_values[i] >= elapsed_values[i - 1], (
            f"Elapsed time decreased: {elapsed_values[i - 1]} -> {elapsed_values[i]} at index {i}"
        )


# ---------------------------------------------------------------------------
# Property 22: Reassignment counter increments on every reassignment event
# Validates: Requirements 7.3
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n_reassignments=st.integers(min_value=1, max_value=20))
def test_p22_reassignment_counter_increments(n_reassignments):
    # Feature: smart-dump-monitoring, Property 22: Reassignment counter increments on every reassignment event
    tracker = MetricsTracker()

    for _ in range(n_reassignments):
        tracker.record_reassignment()

    snapshot = tracker.get_snapshot()
    assert snapshot.reassignments == n_reassignments, (
        f"Expected {n_reassignments} reassignments, got {snapshot.reassignments}"
    )
