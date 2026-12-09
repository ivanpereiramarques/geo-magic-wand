"""
Numerical tools independent of QGIS. All distances in grid cells or map units
as documented.
"""

from .i18n import text
import heapq
import math
import numpy as np
from scipy import ndimage as ndi
from .engine import CROSS
from .barrier_graph import component_labels


def morphology(mask, valid, operation, radius, links=None):
    mask = np.asarray(mask, bool)
    valid = np.asarray(valid, bool)
    if radius <= 0 and operation != 'largest':
        return mask.copy()
    if operation == 'largest':
        labels, n = (
            component_labels(mask, links)
            if links is not None
            else ndi.label(mask, structure=CROSS)
        )
        if not n:
            return mask.copy()
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        return labels == counts.argmax()

    def dilate(a):
        if not a.any():
            return a.copy()
        candidate = (ndi.distance_transform_edt(~a) <= radius) & valid
        if links is None:
            return ndi.binary_propagation(
                a & candidate, structure=CROSS, mask=candidate
            )
        labels, n = component_labels(candidate, links)
        tags = np.unique(labels[a & candidate])
        tags = tags[tags > 0]
        keep = np.zeros(n + 1, bool)
        keep[tags] = True
        return keep[labels]

    def erode(a):
        padded = np.pad(a, 1, constant_values=False)
        return (
            ndi.distance_transform_edt(padded)[1:-1, 1:-1] > radius
        ) & valid

    if operation == 'expand':
        return dilate(mask) | mask
    if operation == 'contract':
        return erode(mask)
    if operation == 'close':
        return (erode(dilate(mask)) | mask) & valid | (mask & ~valid)
    if operation == 'open':
        return dilate(erode(mask)) & mask
    raise ValueError(text('Unknown operation.'))


def remove_component(mask, seed, links=None):
    r, c = seed
    if (
        not (0 <= r < mask.shape[0] and 0 <= c < mask.shape[1])
        or not mask[r, c]
    ):
        raise ValueError(text('Click inside the island to remove.'))
    labels, _ = (
        component_labels(mask, links)
        if links is not None
        else ndi.label(mask, structure=CROSS)
    )
    if not labels[r, c]:
        raise ValueError(
            text('Click in a selected cell away from the boundary.')
        )
    return mask & (labels != labels[r, c])


def similarity(bands, weights, valid, reference, callback=None):
    """
    Robust standardized distance to polygon signature; score, not probability.
    """
    reference = np.asarray(reference, bool) & valid
    if reference.sum() < 3:
        raise ValueError(
            text('The reference area needs at least three valid cells.')
        )
    d2 = np.zeros(valid.shape, np.float32)
    for i, (b, w) in enumerate(zip(bands, weights)):
        v = b[reference]
        lo, center, hi = np.percentile(v, [16, 50, 84])
        scale = max(float(hi - lo) / 2, 0.035)
        d2 += w * ((b - center) / scale) ** 2
        if callback:
            callback((i + 1) / len(bands))
    out = (100 * np.exp(-0.5 * d2)).astype(np.float32)
    out[~valid] = np.nan
    return out


def edge_strength(array, valid):
    a = np.asarray(array, np.float32)
    ok = valid & np.isfinite(a)
    if not ok.any():
        return np.zeros(a.shape, np.float32)
    z = np.where(ok, a, 0)
    weight = ndi.gaussian_filter(ok.astype(np.float32), 1)
    z = ndi.gaussian_filter(z, 1) / np.maximum(weight, 1e-6)
    dy, dx = np.gradient(z)
    mag = np.hypot(dx, dy)
    p = float(np.percentile(mag[ok], 95))
    return np.where(ok, np.clip(mag / max(p, 1e-9), 0, 1), 0).astype(
        np.float32
    )


def contact_cost(
    bands, weights, valid, slope=None, slope_weight=0.7, structures=None
):
    e = np.zeros(valid.shape, np.float32)
    for b, w in zip(bands, weights):
        e += w * edge_strength(b, valid)
    if slope is not None and slope_weight > 0:
        e = (1 - slope_weight) * e + slope_weight * edge_strength(slope, valid)
    if structures is not None:
        e = np.maximum(e, structures.astype(np.float32))
    return np.where(valid, 0.12 + 2.0 * (1 - e) ** 2, np.inf).astype(
        np.float32
    )


def route(cost, start, end, width, callback=None):
    """
    8-neighbour A* in a finite corridor; no diagonal through invalid corners.
    """
    h, w = cost.shape
    r, c = map(int, start)
    t, u = map(int, end)
    if (
        not (0 <= r < h and 0 <= c < w and 0 <= t < h and 0 <= u < w)
        or not np.isfinite(cost[r, c])
        or not np.isfinite(cost[t, u])
    ):
        raise ValueError(
            text('The contact endpoints lie outside the valid area.')
        )
    pad = max(1, int(math.ceil(width)))
    y0 = max(0, min(r, t) - pad)
    y1 = min(h, max(r, t) + pad + 1)
    x0 = max(0, min(c, u) - pad)
    x1 = min(w, max(c, u) + pad + 1)
    if (y1 - y0) * (x1 - x0) > 500000:
        raise ValueError(
            text(
                'Segment too long. Add intermediate points or narrow the '
                'search corridor.'
            )
        )
    z = cost[y0:y1, x0:x1].copy()
    r -= y0
    t -= y0
    c -= x0
    u -= x0
    yy, xx = np.ogrid[: z.shape[0], : z.shape[1]]
    dr = t - r
    dc = u - c
    f = np.clip(
        ((yy - r) * dr + (xx - c) * dc) / max(1, dr * dr + dc * dc), 0, 1
    )
    z[(yy - r - f * dr) ** 2 + (xx - c - f * dc) ** 2 > max(1, width) ** 2] = (
        np.inf
    )
    H, W = z.shape
    src = r * W + c
    dst = t * W + u
    dist = np.full(H * W, np.inf)
    prev = np.full(H * W, -1, np.int32)
    dist[src] = 0
    q = [(0.0, 0.0, src)]
    visited = 0
    lower = float(np.min(z[np.isfinite(z)]))
    steps = [
        (-1, 0, 1),
        (1, 0, 1),
        (0, -1, 1),
        (0, 1, 1),
        (-1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (1, 1, math.sqrt(2)),
    ]
    while q:
        _, d, i = heapq.heappop(q)
        if d > dist[i]:
            continue
        if i == dst:
            path = []
            while i >= 0:
                a, b = divmod(i, W)
                path.append((a + y0, b + x0))
                i = int(prev[i])
            if callback:
                callback(1.0)
            return path[::-1]
        a, b = divmod(i, W)
        visited += 1
        if callback and visited % 1024 == 0:
            callback(min(0.95, visited / (H * W)))
        for dy, dx, length in steps:
            k, neighbor_col = a + dy, b + dx
            if not (0 <= k < H and 0 <= neighbor_col < W) or not np.isfinite(
                z[k, neighbor_col]
            ):
                continue
            if (
                dy
                and dx
                and not (
                    np.isfinite(z[a, neighbor_col]) and np.isfinite(z[k, b])
                )
            ):
                continue
            j = k * W + neighbor_col
            nd = d + length * 0.5 * float(z[a, b] + z[k, neighbor_col])
            if nd < dist[j]:
                dist[j] = nd
                prev[j] = i
                heapq.heappush(
                    q,
                    (nd + lower * math.hypot(k - t, neighbor_col - u), nd, j),
                )
    raise ValueError(
        text(
            'No valid path found. Widen the search corridor or reposition the '
            'points.'
        )
    )


def project_line(point, line):
    """
    Return distance, curvilinear coordinate and nearest point on polyline.
    """
    p = np.asarray(point, float)
    line_vertices = np.asarray(line, float)
    a = line_vertices[:-1]
    v = line_vertices[1:] - a
    length = np.linalg.norm(v, axis=1)
    frac = np.clip(
        np.sum((p - a) * v, axis=1) / np.maximum(length**2, 1e-30), 0, 1
    )
    q = a + frac[:, None] * v
    d = np.linalg.norm(q - p, axis=1)
    i = int(d.argmin())
    return float(d[i]), float(length[:i].sum() + frac[i] * length[i]), q[i]


def line_substring(line, a, b):
    line_vertices = np.asarray(line, float)
    cumulative = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(line_vertices, axis=0), axis=1))
    ]
    reverse = a > b
    lo, hi = sorted((a, b))
    lo = max(0, lo)
    hi = min(float(cumulative[-1]), hi)

    def at(s):
        return np.array(
            [np.interp(s, cumulative, line_vertices[:, i]) for i in (0, 1)]
        )

    out = np.vstack(
        [at(lo), line_vertices[(cumulative > lo) & (cumulative < hi)], at(hi)]
    )
    return out[::-1] if reverse else out


def densify_ring(ring, step):
    ring = np.asarray(ring, float)
    parts = []
    counts = np.maximum(
        1, np.ceil(np.linalg.norm(np.diff(ring, axis=0), axis=1) / step)
    ).astype(np.int64)
    if counts.sum() > 200000:
        raise ValueError(text('Boundary has too many vertices.'))
    for a, b, n in zip(ring[:-1], ring[1:], counts):
        parts.append(a + np.arange(n)[:, None] / n * (b - a))
    return np.vstack(parts)


def splice_arc(ring, line, i, j):
    """
    Replace forward ring arc i→j with exact line substring + endpoint
    connectors.
    """
    ring = np.asarray(ring, float)
    n = len(ring)
    if i == j:
        raise ValueError(text('The anchors coincide.'))
    _, a, _ = project_line(ring[i], line)
    _, b, _ = project_line(ring[j], line)
    if abs(a - b) < 1e-8:
        raise ValueError(text('The structural segment has zero length.'))
    sub = line_substring(line, a, b)
    tail = ring[(np.arange(j, j + (i - j) % n + 1) % n)]
    out = np.vstack([ring[i], sub, tail])
    keep = np.r_[True, np.linalg.norm(np.diff(out, axis=0), axis=1) > 1e-9]
    out = out[keep]
    if np.linalg.norm(out[0] - out[-1]) > 1e-9:
        out = np.vstack([out, out[0]])
    return out


def auto_arcs(ring, line, tol):
    """
    Rank contiguous near-line arcs, excluding a whole ring or point contacts.
    """
    if len(ring) * len(line) > 5000000:
        return []
    r = np.asarray(ring, float)
    line_vertices = np.asarray(line, float)
    # Bounding box rejection before nearest calculations.
    near = np.all(
        (r >= line_vertices.min(axis=0) - tol)
        & (r <= line_vertices.max(axis=0) + tol),
        axis=1,
    )
    for i in np.flatnonzero(near):
        near[i] = project_line(r[i], line_vertices)[0] <= tol
    n = len(r)
    if near.all() or not near.any():
        return []
    starts = np.flatnonzero(near & ~np.roll(near, 1))
    out = []
    for i in starts:
        j = int(i)
        while near[(j + 1) % n]:
            j = (j + 1) % n
        if i == j:
            continue
        _, a, _ = project_line(r[i], line_vertices)
        _, b, _ = project_line(r[j], line_vertices)
        if abs(a - b) >= tol * 0.5:
            out.append((int(i), j, abs(a - b)))
    return sorted(out, key=lambda x: -x[2])
