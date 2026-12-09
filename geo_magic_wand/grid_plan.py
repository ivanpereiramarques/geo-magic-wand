"""
Plan bounded processing grids without changing an active history's lattice.
"""

from .i18n import text
import math


def plan_grid(
    bounds, resolution, max_cells=3_000_000, automatic=False, origin=None
):
    xmin, ymin, xmax, ymax = map(float, bounds)
    res = float(resolution)
    if not all(map(math.isfinite, (xmin, ymin, xmax, ymax, res))) or res <= 0:
        raise ValueError(text('Invalid resolution or extent.'))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(text('The work extent is empty.'))
    if origin is not None and automatic:
        raise ValueError(
            text('A grid with selection history must retain its resolution.')
        )

    def dims(r):
        if origin is None:
            x = math.floor(xmin / r) * r
            y = math.floor(ymin / r) * r
        else:
            x = origin[0] + math.floor((xmin - origin[0]) / r + 1e-8) * r
            y = origin[1] + math.floor((ymin - origin[1]) / r + 1e-8) * r
        nx = int(math.ceil((xmax - x) / r - 1e-8))
        ny = int(math.ceil((ymax - y) / r - 1e-8))
        return x, y, nx, ny

    x, y, nx, ny = dims(res)
    adjusted = False
    if nx * ny > max_cells and automatic:
        # Reserve 20% of the cell budget for subsequent window expansion.
        # Use actual aligned dimensions: bounding-box area alone can
        # undercount.
        target = max(9, int(max_cells * 0.8))
        res *= math.sqrt(nx * ny / target)
        for _ in range(100):
            x, y, nx, ny = dims(res)
            if nx * ny <= target:
                break
            res *= max(1.01, math.sqrt(nx * ny / target) * 1.001)
        adjusted = True
    if nx * ny > max_cells:
        # Explain actual grid size and a starting point for a fresh, manual
        # grid.
        suggested = max(
            1, math.ceil(res * math.sqrt(nx * ny / (max_cells * 0.8)))
        )
        raise ValueError(
            text(
                'Window of {0:,} × {1:,} cells ({2:,} total, limit {3:,}). '
                'Use a smaller area or start a new selection with a cell size '
                'of about {4} m or larger. Current history retained.'
            ).format(nx, ny, nx * ny, max_cells, suggested)
        )
    if nx < 3 or ny < 3:
        raise ValueError(
            text(
                'Window too small. Zoom out or reduce the cell size. For a '
                'narrow work area, adjust its boundary.'
            )
        )
    return x, y, nx, ny, res, adjusted


def same_grid(a, b):
    """
    Compare actual lattice dimensions, CRS and aligned bounds in cell units.
    """
    if a[4:6] != b[4:6] or a[6] != b[6]:
        return False
    res = (a[2] - a[0]) / a[4]
    return all(abs(x - y) <= res * 1e-6 for x, y in zip(a[:4], b[:4]))
