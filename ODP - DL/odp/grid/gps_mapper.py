"""
GPS/Grid mapper for the Smart Dump Monitoring system.

Converts GPS coordinates to grid cells using Web Mercator projection (EPSG:3857).
"""

import math

from pyproj import Transformer
from shapely.geometry import Point, Polygon as ShapelyPolygon

from odp.models import Grid, CellID, OutOfBoundsError


class GPSGridMapper:
    def __init__(self, polygon: list[tuple[float, float]], cell_size_m: float = 5.0):
        """
        Args:
            polygon: list of (lat, lon) tuples, at least 3 points
            cell_size_m: size of each grid cell in metres
        Raises:
            ValueError: if fewer than 3 polygon points are provided
        """
        if len(polygon) < 3:
            raise ValueError(
                f"Polygon must have at least 3 points, got {len(polygon)}"
            )

        self._polygon_latlon = polygon
        self._cell_size_m = cell_size_m

        # Transformer: lat/lon (EPSG:4326) → Web Mercator (EPSG:3857)
        # always_xy=True means input order is (lon, lat) → (x, y)
        self._transformer = Transformer.from_crs(
            "EPSG:4326", "EPSG:3857", always_xy=True
        )

        # Project polygon vertices to metric coords
        self._proj_vertices = [
            self._transformer.transform(lon, lat)
            for lat, lon in polygon
        ]

        # Bounding box in projected space
        xs = [p[0] for p in self._proj_vertices]
        ys = [p[1] for p in self._proj_vertices]
        self._min_x = min(xs)
        self._min_y = min(ys)
        self._max_x = max(xs)
        self._max_y = max(ys)

        # Shapely polygon (in projected coords) for containment checks
        self._shapely_polygon = ShapelyPolygon(self._proj_vertices)

        # Store origin lat/lon (first vertex of the polygon)
        self._origin_lat = polygon[0][0]
        self._origin_lon = polygon[0][1]

    def build_grid(self) -> Grid:
        """
        Build a grid of cells covering the polygon bounding box.
        Only cells whose CENTER lies within the polygon are included.
        entry_points: 2 fixed gate cells at top-left and bottom-left corners.
        """
        cell_size = self._cell_size_m

        rows = math.ceil((self._max_y - self._min_y) / cell_size)
        cols = math.ceil((self._max_x - self._min_x) / cell_size)

        rows = max(rows, 1)
        cols = max(cols, 1)

        cells: list[list[CellID]] = []
        cell_set: set[CellID] = set()

        for row in range(rows):
            for col in range(cols):
                cx = self._min_x + col * cell_size + cell_size / 2
                cy = self._min_y + row * cell_size + cell_size / 2
                if self._shapely_polygon.contains(Point(cx, cy)):
                    cell_id: CellID = (row, col)
                    cells.append([cell_id])
                    cell_set.add(cell_id)

        # Entry gates: top-left corner and bottom-left corner (col 0 only)
        # These are the 2 real access roads into the dump site
        entry_points: list[CellID] = []
        for r in range(rows):
            cid = (r, 0)
            if cid in cell_set:
                entry_points.append(cid)
                break  # top-left gate
        for r in range(rows - 1, -1, -1):
            cid = (r, 0)
            if cid in cell_set:
                if cid not in entry_points:
                    entry_points.append(cid)
                break  # bottom-left gate

        # Fallback: if only one unique entry found, add top-right as second gate
        if len(entry_points) < 2:
            for c in range(cols - 1, -1, -1):
                cid = (0, c)
                if cid in cell_set and cid not in entry_points:
                    entry_points.append(cid)
                    break

        return Grid(
            rows=rows,
            cols=cols,
            cell_size_m=cell_size,
            origin_lat=self._origin_lat,
            origin_lon=self._origin_lon,
            cells=cells,
            entry_points=entry_points,
        )

    def gps_to_cell(self, lat: float, lon: float) -> tuple[int, int]:
        """
        Convert a GPS coordinate to a (row, col) grid cell.

        Raises:
            OutOfBoundsError: if the point is outside the polygon
        """
        x, y = self._transformer.transform(lon, lat)

        if not self._shapely_polygon.contains(Point(x, y)):
            raise OutOfBoundsError(
                f"GPS coordinate ({lat}, {lon}) is outside the polygon"
            )

        col = int(math.floor((x - self._min_x) / self._cell_size_m))
        row = int(math.floor((y - self._min_y) / self._cell_size_m))

        return (row, col)
