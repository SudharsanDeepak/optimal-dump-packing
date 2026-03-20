"""
Unit tests for GPSGridMapper.

Feature: smart-dump-monitoring
"""

import pytest

from odp.grid.gps_mapper import GPSGridMapper
from odp.models import Grid, OutOfBoundsError


# A simple rectangular polygon near the equator (lat, lon)
VALID_POLYGON = [
    (-0.005, -0.005),
    (-0.005,  0.005),
    ( 0.005,  0.005),
    ( 0.005, -0.005),
]


def test_invalid_polygon_raises_value_error():
    """Polygon with fewer than 3 points raises ValueError."""
    with pytest.raises(ValueError):
        GPSGridMapper([(0.0, 0.0), (0.001, 0.001)], cell_size_m=5.0)


def test_out_of_bounds_raises_error():
    """Coordinate far outside the polygon raises OutOfBoundsError."""
    mapper = GPSGridMapper(VALID_POLYGON, cell_size_m=5.0)
    with pytest.raises(OutOfBoundsError):
        mapper.gps_to_cell(90.0, 180.0)  # far outside


def test_build_grid_returns_grid():
    """Valid polygon returns a Grid with rows > 0 and cols > 0."""
    mapper = GPSGridMapper(VALID_POLYGON, cell_size_m=5.0)
    grid = mapper.build_grid()

    assert isinstance(grid, Grid)
    assert grid.rows > 0
    assert grid.cols > 0


def test_gps_to_cell_inside_polygon():
    """Coordinate inside the polygon returns a valid (row, col) tuple."""
    mapper = GPSGridMapper(VALID_POLYGON, cell_size_m=5.0)
    grid = mapper.build_grid()

    # Centre of the polygon
    result = mapper.gps_to_cell(0.0, 0.0)

    assert isinstance(result, tuple)
    assert len(result) == 2
    row, col = result
    assert 0 <= row < grid.rows
    assert 0 <= col < grid.cols
