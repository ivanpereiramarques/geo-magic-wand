"""Zero-width structural barriers on the four-neighbour raster graph.
Coordinates in cell units: cell (r,c) has centre (c+.5,r+.5).
No pixel strip is removed: only intersected centre-to-centre links are blocked.
"""

import math
import numpy as np
from scipy import ndimage as ndi

EPS = 1e-8


def blocked_links(shape, segments):
    ny, nx = shape
    h = np.zeros((ny, max(0, nx - 1)), bool)
    v = np.zeros((max(0, ny - 1), nx), bool)
    nodes = np.zeros(shape, bool)

    def mark_horizontal(row, x):
        u = x - 0.5
        k = math.floor(u)
        if abs(u - round(u)) <= EPS:
            k = int(round(u))
            if 0 <= k < nx:
                nodes[row, k] = True
            for j in (k - 1, k):
                if 0 <= j < nx - 1:
                    h[row, j] = True
        elif 0 <= k < nx - 1:
            h[row, k] = True

    def mark_vertical(col, y):
        u = y - 0.5
        k = math.floor(u)
        if abs(u - round(u)) <= EPS:
            k = int(round(u))
            if 0 <= k < ny:
                nodes[k, col] = True
            for j in (k - 1, k):
                if 0 <= j < ny - 1:
                    v[j, col] = True
        elif 0 <= k < ny - 1:
            v[k, col] = True

    for x0, y0, x1, y1 in segments:
        dx = x1 - x0
        dy = y1 - y0
        if abs(dx) < EPS and abs(dy) < EPS:
            continue
        if abs(dy) > EPS:
            for r in range(
                max(0, math.ceil(min(y0, y1) - 0.5 - EPS)),
                min(ny - 1, math.floor(max(y0, y1) - 0.5 + EPS)) + 1,
            ):
                t = (r + 0.5 - y0) / dy
                mark_horizontal(r, x0 + t * dx)
        elif abs(y0 - 0.5 - round(y0 - 0.5)) <= EPS:
            r = int(round(y0 - 0.5))
            if 0 <= r < ny:
                lo, hi = sorted((x0, x1))
                # Centre-to-centre intervals intersecting the collinear line.
                a = max(0, math.ceil(lo - 1.5 - EPS))
                b = min(nx - 2, math.floor(hi - 0.5 + EPS))
                if a <= b:
                    h[r, a: b + 1] = True
                a = max(0, math.ceil(lo - 0.5 - EPS))
                b = min(nx - 1, math.floor(hi - 0.5 + EPS))
                if a <= b:
                    nodes[r, a: b + 1] = True
        if abs(dx) > EPS:
            for c in range(
                max(0, math.ceil(min(x0, x1) - 0.5 - EPS)),
                min(nx - 1, math.floor(max(x0, x1) - 0.5 + EPS)) + 1,
            ):
                t = (c + 0.5 - x0) / dx
                mark_vertical(c, y0 + t * dy)
        elif abs(x0 - 0.5 - round(x0 - 0.5)) <= EPS:
            c = int(round(x0 - 0.5))
            if 0 <= c < nx:
                lo, hi = sorted((y0, y1))
                a = max(0, math.ceil(lo - 1.5 - EPS))
                b = min(ny - 2, math.floor(hi - 0.5 + EPS))
                if a <= b:
                    v[a: b + 1, c] = True
                a = max(0, math.ceil(lo - 0.5 - EPS))
                b = min(ny - 1, math.floor(hi - 0.5 + EPS))
                if a <= b:
                    nodes[a: b + 1, c] = True
    # Degenerate centre-on-line nodes have no unambiguous side. Their pixels
    # remain available to final vector finishing, but not as graph transit.
    h |= nodes[:, :-1] | nodes[:, 1:]
    v |= nodes[:-1, :] | nodes[1:, :]
    return h, v, nodes


def reachable(mask, seed, links=None):
    if links is None:
        marker = np.zeros_like(mask, bool)
        marker[seed] = True
        return ndi.binary_propagation(
            marker, structure=ndi.generate_binary_structure(2, 1), mask=mask
        )
    h, v, nodes = links
    mask = np.asarray(mask, bool) & ~nodes
    if not mask[seed]:
        return np.zeros_like(mask)
    # Embed the graph in a doubled grid. Midpoints represent allowed links;
    # odd/odd intersections are always false, so no diagonal shortcut exists.
    ny, nx = mask.shape
    grid = np.zeros((2 * ny - 1, 2 * nx - 1), bool)
    grid[::2, ::2] = mask
    grid[::2, 1::2] = mask[:, :-1] & mask[:, 1:] & ~h
    grid[1::2, ::2] = mask[:-1, :] & mask[1:, :] & ~v
    labels, _ = ndi.label(grid)
    tag = labels[2 * seed[0], 2 * seed[1]]
    return labels[::2, ::2] == tag


def local_good(valid, seed, radius, links):
    r, c = seed
    y0 = max(0, r - radius)
    x0 = max(0, c - radius)
    y1 = min(valid.shape[0], r + radius + 1)
    x1 = min(valid.shape[1], c + radius + 1)
    sl = (slice(y0, y1), slice(x0, x1))
    good = valid[sl]
    if links is not None:
        h, v, nodes = links
        local = (h[y0:y1, x0: x1 - 1], v[y0: y1 - 1, x0:x1], nodes[sl])
        good = reachable(good, (r - y0, c - x0), local)
    return sl, good


def component_labels(mask, links):
    """Label selected centres without allowing a connection across a fault."""
    h, v, nodes = links
    mask = np.asarray(mask, bool) & ~nodes
    ny, nx = mask.shape
    graph = np.zeros((2 * ny - 1, 2 * nx - 1), bool)
    graph[::2, ::2] = mask
    graph[::2, 1::2] = mask[:, :-1] & mask[:, 1:] & ~h
    graph[1::2, ::2] = mask[:-1, :] & mask[1:, :] & ~v
    labels, n = ndi.label(graph)
    return labels[::2, ::2].copy(), n
