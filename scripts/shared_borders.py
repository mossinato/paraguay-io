"""Simplify neighbouring polygons together, so they keep one common border.

Simplifying each polygon alone gives the two sides of a border different lines,
which leaves gaps and overlaps. Here every border is cut out once, simplified
once, and the polygons are built again from the result.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import shapely

# Closes gaps of a few centimeters in the source, so both sides share one line.
SNAP_GRID_M = 0.1


def simplify_shared_borders(
    frame: gpd.GeoDataFrame, *, tolerance_m: float, metric_crs: str, precision: int
) -> gpd.GeoSeries:
    """Return simplified polygons in the CRS of ``frame``, in the same order.

    No border moves more than about ``tolerance_m``. Raises if a polygon would be
    lost or split, or if the result has a gap or an overlap.
    """
    if frame.crs is None:
        raise ValueError("The polygons need a CRS.")
    polygons = frame.geometry.to_crs(metric_crs).to_numpy()
    noded = shapely.union_all(shapely.boundary(polygons), grid_size=SNAP_GRID_M)
    borders = shapely.get_parts(shapely.line_merge(noded))
    simplified = gpd.GeoSeries(shapely.simplify(borders, tolerance_m), crs=metric_crs)
    rounded = shapely.transform(
        simplified.to_crs(frame.crs).to_numpy(), lambda points: points.round(precision)
    )
    cells = shapely.get_parts(shapely.polygonize(shapely.get_parts(shapely.union_all(rounded))))
    inner = gpd.GeoSeries(shapely.point_on_surface(cells), crs=frame.crs).to_crs(metric_crs)
    cell_index, owner = shapely.STRtree(polygons).query(inner.to_numpy(), predicate="within")
    if sorted(owner) != list(range(len(polygons))) or len(cell_index) != len(cells):
        raise ValueError(
            f"{len(polygons)} polygons became {len(cells)} after simplifying with a "
            f"tolerance of {tolerance_m} m."
        )
    result = np.empty(len(polygons), dtype=object)
    result[owner] = cells[cell_index]
    if not shapely.is_valid(result).all() or not shapely.coverage_is_valid(result):
        raise ValueError("The simplified polygons have a gap or an overlap.")
    return gpd.GeoSeries(result, index=frame.index, crs=frame.crs)
