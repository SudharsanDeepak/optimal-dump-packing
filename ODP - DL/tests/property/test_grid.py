"""
Property-based tests for the GPS/Grid mapper.

Feature: smart-dump-monitoring
"""

import math

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from shapely.geometry import Point, Polygon as ShapelyPolygon
from pyproj import Transformer

from odp.grid.gps_mapper import GPSGridMapper


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rect_polygon(base_lat: float, base_lon: float, delta: float) -> list[tuple[float, float]]:
    """Return a rectangular polygon (4 corners) around a base coordinate."""
    return [
        (base_lat - delta, base_lon - delta),
        (base_lat - delta, base_lon + delta),
        (base_lat + delta, base_lon + delta),
        (base_lat + delta, base_lon - delta),
    ]


def _projected_polygon(polygon_latlon: list[tuple[float, float]]) -> ShapelyPolygon:
    """Project a lat/lon polygon to EPSG:3857 and return a Shapely polygon."""
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    proj = [transformer.transform(lon, lat) for lat, lon in polygon_latlon]
    return ShapelyPolygon(proj)


# ---------------------------------------------------------------------------
# Property 9: All grid cells are inside the GPS polygon
# Validates: Requirements 3.1
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    base_lat=st.floats(min_value=-0.01, max_value=0.01),
    base_lon=st.floats(min_value=-0.01, max_value=0.01),
    delta=st.floats(min_value=0.0005, max_value=0.005),
)
def test_p9_all_cells_inside_polygon(base_lat, base_lon, delta):
    # Feature: smart-dump-monitoring, Property 9: All grid cells are inside the GPS polygon
    polygon = _make_rect_polygon(base_lat, base_lon, delta)
    mapper = GPSGridMapper(polygon, cell_size_m=5.0)
    grid = mapper.build_grid()

    shapely_poly = _projected_polygon(polygon)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    min_x = min(transformer.transform(lon, lat)[0] for lat, lon in polygon)
    min_y = min(transformer.transform(lon, lat)[1] for lat, lon in polygon)
    cell_size = grid.cell_size_m

    for cell_list in grid.cells:
        for (row, col) in cell_list:
            cx = min_x + col * cell_size + cell_size / 2
            cy = min_y + row * cell_size + cell_size / 2
            assert shapely_poly.contains(Point(cx, cy)), (
                f"Cell ({row}, {col}) center ({cx:.2f}, {cy:.2f}) is outside the polygon"
            )


# ---------------------------------------------------------------------------
# Property 10: GPS-to-cell mapping is consistent (deterministic)
# Validates: Requirements 3.2
# ---------------------------------------------------------------------------

# Fixed polygon for determinism tests (small rectangle near equator)
_FIXED_POLYGON = [
    (-0.005, -0.005),
    (-0.005,  0.005),
    ( 0.005,  0.005),
    ( 0.005, -0.005),
]

# Precompute projected bounds for generating points inside the polygon
_TRANSFORMER = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
_PROJ_VERTS = [_TRANSFORMER.transform(lon, lat) for lat, lon in _FIXED_POLYGON]
_MIN_X = min(p[0] for p in _PROJ_VERTS)
_MAX_X = max(p[0] for p in _PROJ_VERTS)
_MIN_Y = min(p[1] for p in _PROJ_VERTS)
_MAX_Y = max(p[1] for p in _PROJ_VERTS)


def _proj_to_latlon(x: float, y: float) -> tuple[float, float]:
    """Convert EPSG:3857 (x, y) back to (lat, lon)."""
    inv = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(x, y)
    return lat, lon


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    frac_x=st.floats(min_value=0.1, max_value=0.9),
    frac_y=st.floats(min_value=0.1, max_value=0.9),
)
def test_p10_gps_to_cell_determinism(frac_x, frac_y):
    # Feature: smart-dump-monitoring, Property 10: GPS-to-cell mapping is consistent
    # Generate a point strictly inside the fixed polygon
    x = _MIN_X + frac_x * (_MAX_X - _MIN_X)
    y = _MIN_Y + frac_y * (_MAX_Y - _MIN_Y)
    lat, lon = _proj_to_latlon(x, y)

    mapper = GPSGridMapper(_FIXED_POLYGON, cell_size_m=5.0)

    result1 = mapper.gps_to_cell(lat, lon)
    result2 = mapper.gps_to_cell(lat, lon)

    assert result1 == result2, (
        f"gps_to_cell({lat}, {lon}) returned different results: {result1} vs {result2}"
    )


# ---------------------------------------------------------------------------
# Property 11: Grid cell state is always a valid enum value
# Validates: Requirements 4.1
# ---------------------------------------------------------------------------

import tempfile

from odp.grid.state_manager import GridStateManager
from odp.models import CellState


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    row=st.integers(min_value=0, max_value=4),
    col=st.integers(min_value=0, max_value=4),
    state=st.sampled_from(list(CellState)),
)
def test_p11_state_round_trip(row, col, state):
    # Feature: smart-dump-monitoring, Property 11: Grid cell state is always a valid enum value
    cell_id = (row, col)
    cells = [(r, c) for r in range(5) for c in range(5)]

    with tempfile.TemporaryDirectory() as tmpdir:
        state_file = f"{tmpdir}/state.json"
        manager = GridStateManager(cells, state_file=state_file)

        manager.set_state(cell_id, state)
        result = manager.get_state(cell_id)

        assert result == state, f"Expected {state}, got {result}"
        assert isinstance(result, CellState), f"Returned value {result!r} is not a CellState member"
        assert result in CellState, f"{result!r} is not a valid CellState enum member"
