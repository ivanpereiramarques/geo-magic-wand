"""Numerical core; no dependency on QGIS or GDAL."""

from .i18n import text
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from .barrier_graph import reachable, local_good

CROSS = ndi.generate_binary_structure(2, 1)


def grow(arrays, weights, seed, tolerance, blocked=None):
    """Weighted RMS distance from seed, in units of local P02–P98 range."""
    shape = arrays[0].shape
    valid = np.ones(shape, bool)
    d2 = np.zeros(shape, np.float32)
    total = 0.0
    for a, w in zip(arrays, weights):
        if w <= 0:
            continue
        finite = np.isfinite(a)
        valid &= finite
        if not finite[seed]:
            raise ValueError(
                text('The clicked cell contains NoData in an active channel.')
            )
        lo, hi = np.percentile(a[finite], [2, 98])
        scale = float(hi - lo)
        if scale <= 0:
            scale = float(np.ptp(a[finite]))
        if scale <= 0:
            continue
        z = np.where(finite, (a - a[seed]) / scale, 0)
        d2 += w * z * z
        total += w
    if total <= 0:
        raise ValueError(
            text(
                'No active channel has radiometric variation within this '
                'window.'
            )
        )
    if blocked is not None:
        valid &= ~blocked
    if not valid[seed]:
        raise ValueError(
            text('The clicked cell contains NoData or lies on a barrier.')
        )
    eligible = valid & (d2 <= total * tolerance * tolerance)
    marker = np.zeros(shape, bool)
    marker[seed] = True
    return (
        ndi.binary_propagation(marker, structure=CROSS, mask=eligible),
        valid,
    )


def slope_edges(slope):
    """Magnitude of local slope change, robustly scaled to [0,1]."""
    valid = np.isfinite(slope)
    if not valid.any():
        raise ValueError(
            text('The slope raster has no valid data within this window.')
        )
    z = np.where(valid, slope, 0).astype(np.float32)
    gy, gx = np.gradient(z)
    good = ndi.binary_erosion(valid, structure=CROSS, border_value=0)
    g = np.where(good, np.hypot(gx, gy), 0)
    pos = g[g > 0]
    if not pos.size:
        return np.zeros_like(g)
    p = np.percentile(pos, 95)
    return np.clip(g / p, 0, 1)


def refine(mask, valid, slope, seed, width_px, strength, links=None):
    """Binary graph cut in a finite boundary band. High slope-gradient edges
    reduce the boundary penalty; a unary penalty anchors the radiometric mask.
    Fixed exterior, NoData/barriers, and seed cannot change.
    """
    if width_px <= 0 or strength <= 0 or mask.all() or not mask.any():
        return mask.copy()
    edges = slope_edges(slope)
    if not edges.any():
        return mask.copy()
    di = ndi.distance_transform_edt(mask)
    do = ndi.distance_transform_edt(~mask)
    dist = np.where(mask, di, do)
    band = (dist <= width_px) & valid & np.isfinite(slope)
    band[[0, -1], :] = False
    band[:, [0, -1]] = False
    seeds = [seed] if isinstance(seed, tuple) else seed
    for point in seeds:
        band[point] = False
    n = int(band.sum())
    if n == 0:
        return mask.copy()
    if n > 200000:
        raise ValueError(
            text(
                'The adjustment zone exceeds 200,000 cells. Reduce the window '
                'or the adjustment distance.'
            )
        )
    idx = np.full(mask.shape, -1, dtype=np.int32)
    idx[band] = np.arange(n, dtype=np.int32)
    rr, cc = np.where(band)
    # Unary disagreement grows with distance from preliminary boundary.
    penalty = np.rint(
        1000
        * (0.15 + 1.8 * dist[band] / max(width_px, 1))
        / max(strength, 0.05)
    ).astype(np.int64)
    source, sink = n, n + 1
    src_cap = np.where(mask[band], penalty, 0).astype(np.int64)
    snk_cap = np.where(mask[band], 0, penalty).astype(np.int64)
    rows, cols, vals = [], [], []
    for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        r2, c2 = rr + dr, cc + dc
        j = idx[r2, c2]
        # Cheap to cut at a strong change in slope, expensive elsewhere.
        g = np.maximum(edges[rr, cc], edges[r2, c2])
        cap = np.maximum(1, np.rint(3500 * (1 - 0.95 * strength * g))).astype(
            np.int64
        )
        allowed_link = np.ones(rr.shape, bool)
        if links is not None:
            h, v, _ = links
            if dc:
                allowed_link = ~h[rr, np.minimum(cc, c2)]
            else:
                allowed_link = ~v[np.minimum(rr, r2), cc]
        active = (j >= 0) & allowed_link
        rows.append(idx[rr[active], cc[active]])
        cols.append(j[active])
        vals.append(cap[active])
        fixed = (j < 0) & allowed_link
        inside = mask[r2, c2]
        src_cap[fixed & inside] += cap[fixed & inside]
        snk_cap[fixed & ~inside] += cap[fixed & ~inside]
    ids = np.arange(n, dtype=np.int32)
    rows.extend([np.full(n, source, dtype=np.int32), ids])
    cols.extend([ids, np.full(n, sink, dtype=np.int32)])
    vals.extend([src_cap, snk_cap])
    graph = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n + 2, n + 2),
    ).tocsr()
    graph.eliminate_zeros()
    flow = maximum_flow(graph, source, sink).flow
    residual = (graph - flow).tocsr()
    residual.data[residual.data <= 0] = 0
    residual.eliminate_zeros()
    flow_reached = breadth_first_order(
        residual, source, directed=True, return_predecessors=False
    )
    inside = np.zeros(n + 2, bool)
    inside[flow_reached] = True
    out = mask.copy()
    out[band] = inside[:n]
    out &= valid
    # Keep only the component connected to the clicked pixel.
    marker = np.zeros_like(out)
    for point in seeds:
        marker[point] = True
    if links is not None:
        reached = np.zeros_like(out)
        for point in seeds:
            reached |= reachable(out, point, links)
        return reached
    return ndi.binary_propagation(marker, structure=CROSS, mask=out)


def features(arrays, weights, mode='linear', allowed=None):
    """Normalize only within the common valid working region."""
    valid = (
        np.ones(arrays[0].shape, bool)
        if allowed is None
        else np.asarray(allowed, bool).copy()
    )
    active = [
        (np.asarray(a, dtype=np.float32), w)
        for a, w in zip(arrays, weights)
        if w > 0
    ]
    for a, w in active:
        valid &= np.isfinite(a)
    if not valid.any():
        raise ValueError(
            text('The input rasters share no valid cells in the work area.')
        )
    bands = []
    ws = []
    for a, w in active:
        z = a
        if mode == 'asinh':
            v = np.abs(a[valid])
            pos = v[v > 0]
            scale = float(np.median(pos)) if pos.size else 1.0
            z = np.arcsinh(a / max(scale, 1e-12))
        lo, hi = np.percentile(z[valid], [2, 98])
        scale = float(hi - lo)
        if scale <= 0:
            scale = float(np.ptp(z[valid]))
        if scale <= 0:
            continue
        bands.append(np.where(valid, (z - lo) / scale, 0).astype(np.float32))
        ws.append(w)
    if not bands:
        raise ValueError(
            text('No active channel varies within the work area.')
        )
    return bands, np.asarray(ws, dtype=np.float32) / sum(ws), valid


def grow_prepared(
    bands, weights, valid, seed, tolerance, radius=1, links=None
):
    r, c = seed
    if (
        not (0 <= r < valid.shape[0] and 0 <= c < valid.shape[1])
        or not valid[r, c]
    ):
        raise ValueError(
            text(
                'The click falls outside the valid area, on NoData or on a '
                'barrier.'
            )
        )
    sl, good = local_good(valid, seed, radius, links)
    d2 = np.zeros(valid.shape, np.float32)
    for b, w in zip(bands, weights):
        center = float(np.median(b[sl][good]))
        d2 += w * (b - center) ** 2
    marker = np.zeros_like(valid)
    marker[r, c] = True
    return reachable(
        valid & ((d2 <= tolerance * tolerance) | marker), seed, links
    )


class MaskHistory:
    """Packed snapshots; independent operations, bounded memory, undo/redo."""

    def __init__(self, shape, limit=100):
        self.shape = shape
        self.limit = limit
        self.index = 0
        self.states = [np.packbits(np.zeros(shape, bool).ravel())]
        self.anchor_states = [
            ()
        ]  # None: manual geometry edit; tuple: positive wand seeds

    @property
    def current(self):
        return (
            np.unpackbits(
                self.states[self.index], count=int(np.prod(self.shape))
            )
            .reshape(self.shape)
            .astype(bool)
        )

    @property
    def can_undo(self):
        return self.index > 0

    @property
    def can_redo(self):
        return self.index < len(self.states) - 1

    @property
    def anchors(self):
        return self.anchor_states[self.index]

    @staticmethod
    def next_anchors(old, new, op, anchor=None):
        if anchor is None:
            return None  # manual edit: use geometric support instead
        if op == 'replace':
            return (anchor,)
        if old is None:
            return None
        kept = tuple(a for a in old if new[a])
        if op == 'add' and anchor not in kept and new[anchor]:
            kept += (anchor,)
        return kept if kept else (None if new.any() else ())

    def apply(self, region, op, anchor=None):
        region = np.asarray(region, bool)
        if region.shape != self.shape:
            raise ValueError(text('Incompatible mask.'))
        old = self.current
        if op == 'add':
            new = old | region
        elif op == 'subtract':
            new = old & ~region
        elif op == 'replace':
            new = region
        else:
            raise ValueError(text('Unknown operation.'))
        anchors = self.next_anchors(self.anchors, new, op, anchor)
        if np.array_equal(old, new) and anchors == self.anchors:
            return
        self.states = self.states[: self.index + 1] + [
            np.packbits(new.ravel())
        ]
        self.anchor_states = self.anchor_states[: self.index + 1] + [anchors]
        if len(self.states) > self.limit + 1:
            self.states.pop(0)
            self.anchor_states.pop(0)
        self.index = len(self.states) - 1

    def step(self, direction):
        self.index = max(0, min(len(self.states) - 1, self.index + direction))


def cleanup_mask(mask, valid, max_hole=0, min_island=0):
    out = mask.copy() & valid
    if max_hole > 0:
        filled = ndi.binary_fill_holes(out, structure=CROSS)
        labels, n = ndi.label(filled & ~out, structure=CROSS)
        counts = np.bincount(labels.ravel())
        forbidden = np.unique(labels[~valid])
        keep = counts <= max_hole
        keep[0] = False
        keep[forbidden] = False
        out |= keep[labels]
    if min_island > 0:
        labels, n = ndi.label(out, structure=CROSS)
        keep = np.bincount(labels.ravel()) >= min_island
        keep[0] = False
        out = keep[labels]
    return out & valid


def brush_mask(shape, points, radius):
    """Rasterize continuous round brush strokes with a distance transform."""
    marker = np.zeros(shape, bool)
    from math import ceil, hypot

    for a, b in zip(points, points[1:] or points):
        n = max(
            1, min(4 * sum(shape), ceil(hypot(b[0] - a[0], b[1] - a[1]) * 2))
        )
        rr = np.floor(np.linspace(a[0], b[0], n + 1)).astype(int)
        cc = np.floor(np.linspace(a[1], b[1], n + 1)).astype(int)
        ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        marker[rr[ok], cc[ok]] = True
    return (
        (ndi.distance_transform_edt(~marker) <= radius)
        if marker.any()
        else marker
    )


def merge_fragments(labels, min_pixels):
    """
    Merge small connected components into the most adjacent nonzero class.
    """
    if min_pixels <= 1:
        return labels
    out = labels.copy()
    for k in np.unique(labels):
        if k == 0:
            continue
        comps, n = ndi.label(out == k, structure=CROSS)
        counts = np.bincount(comps.ravel())
        for i, sl in enumerate(ndi.find_objects(comps), 1):
            if sl is None or counts[i] >= min_pixels:
                continue
            ext = tuple(
                slice(max(0, t.start - 1), min(dim, t.stop + 1))
                for t, dim in zip(sl, out.shape)
            )
            local = out[ext]
            obj = (comps[ext] == i) & (local == k)
            neighbors = local[ndi.binary_dilation(obj, structure=CROSS) & ~obj]
            neighbors = neighbors[(neighbors > 0) & (neighbors != k)]
            if neighbors.size:
                local[obj] = np.bincount(neighbors).argmax()
    return out


def grow_multi(
    arrays, weights, seeds, tolerance, blocked=None, radius=1, mode='linear'
):
    bands, ws, valid = features(arrays, weights, mode)
    if blocked is not None:
        valid &= ~blocked
    marker = np.zeros_like(valid)
    eligible = np.zeros_like(valid)
    for r, c in seeds:
        if not valid[r, c]:
            raise ValueError(
                text('The seed cell contains NoData or lies on a barrier.')
            )
        marker[r, c] = True
        sl = (
            slice(max(0, r - radius), r + radius + 1),
            slice(max(0, c - radius), c + radius + 1),
        )
        good = valid[sl]
        d2 = np.zeros(valid.shape, np.float32)
        for b, w in zip(bands, ws):
            center = float(np.median(b[sl][good]))
            d2 += w * (b - center) ** 2
        eligible |= d2 <= tolerance * tolerance
    eligible = (eligible | marker) & valid
    return (
        ndi.binary_propagation(marker, structure=CROSS, mask=eligible),
        valid,
    )


def auto_domains(
    arrays, weights, allowed, nclasses, mode='linear', passes=1, min_pixels=0
):
    """
    Deterministic sampled k-means; contiguous objects are polygonized later.
    """
    from scipy.cluster.vq import kmeans2, vq

    bands, ws, valid = features(arrays, weights, mode, allowed)
    count = int(valid.sum())
    if count < nclasses:
        raise ValueError(
            text('Too few valid pixels for the requested number of classes.')
        )
    data = np.column_stack(
        [b[valid] * np.sqrt(w) for b, w in zip(bands, ws)]
    ).astype(np.float32)
    rng = np.random.RandomState(42)
    sample = data[rng.choice(count, min(count, 50000), replace=False)]
    # deterministic k-means++ initialization, compatible with older SciPy
    centers = [sample[rng.randint(len(sample))]]
    dist = np.sum((sample - centers[0]) ** 2, axis=1)
    for i in range(1, nclasses):
        total = dist.sum(dtype=np.float64)
        if total <= 0:
            break
        idx = rng.choice(len(sample), p=dist.astype(np.float64) / total)
        centers.append(sample[idx])
        dist = np.minimum(dist, np.sum((sample - centers[-1]) ** 2, axis=1))
    centers, _ = kmeans2(
        sample, np.asarray(centers), iter=25, minit='matrix', missing='warn'
    )
    labels = np.zeros(valid.shape, np.int32)
    ids = np.flatnonzero(valid)
    for start in range(0, count, 100000):
        lab, _ = vq(data[start: start + 100000], centers)
        labels.flat[ids[start: start + 100000]] = lab + 1
    # Majority only among immediate four-neighbours; never fill excluded cells.
    for _ in range(passes):
        pad = np.pad(labels, 1)
        ns = [pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]
        out = labels.copy()
        for k in range(1, len(centers) + 1):
            votes = sum((v == k).astype(np.uint8) for v in ns)
            out[(votes >= 3) & valid] = k
        labels = out
    return merge_fragments(labels, min_pixels)


def cell_inside(shape, seed):
    r, c = seed
    return 0 <= r < shape[0] and 0 <= c < shape[1]


def click_problem(context, seed):
    if not cell_inside(context['valid'].shape, seed):
        return text(
            'Click outside the processing window. Start a new selection with '
            'a plain click and check the work area and raster coverage.'
        )
    causes = []
    if context['area_block'][seed]:
        causes.append(text('outside the area of interest'))
    if context['structural_block'][seed]:
        causes.append(text('on a structural barrier'))
    if context['existing_block'][seed]:
        causes.append(
            text('inside an existing polygon with overlap prevention enabled')
        )
    missing = [
        n
        for n, a in zip(context['input_names'], context['arrays'])
        if not np.isfinite(a[seed])
    ]
    if missing:
        causes.append(text('NoData in rasters: ') + ', '.join(missing))
    if causes:
        return text('Click blocked: ') + '; '.join(causes) + '.'
    if not context['valid'][seed]:
        return text('Invalid cell in the processing mask.')
    return None


def filter_arrays(arrays, valid, kind, radius):
    """
    Filter without extending data into NoData; nearest valid fills only for
    convolution.
    """
    if kind == 'none' or radius <= 0:
        return arrays
    if not valid.any():
        raise ValueError(text('No valid pixels to filter.'))
    idx = ndi.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    out = []
    for a in arrays:
        z = np.asarray(a, dtype=np.float32)[tuple(idx)]
        if kind == 'median':
            z = ndi.median_filter(z, size=2 * radius + 1)
        else:
            z = ndi.gaussian_filter(z, sigma=max(0.5, radius / 2), truncate=3)
        out.append(np.where(valid, z, np.nan).astype(np.float32))
    return out


def grow_adaptive(
    arrays,
    weights,
    bands,
    ws,
    valid,
    seed,
    tolerance,
    radius=1,
    mode='absolute',
    percentile=70,
    links=None,
    diagnostics=None,
):
    """
    Connected selection; conservative similarity fallback if the anomaly seed
    lacks contrast.
    """
    if mode == 'absolute':
        return grow_prepared(bands, ws, valid, seed, tolerance, radius, links)
    if not cell_inside(valid.shape, seed) or not valid[seed]:
        raise ValueError(text('Invalid seed cell.'))
    r, c = seed
    sl, good = local_good(valid, seed, radius, links)
    w = np.asarray(weights, dtype=float)
    w /= w.sum()
    if mode in ('high', 'low'):
        # Percentile ranks are deliberately NOT used: preserve amplitude of the
        # anomaly.
        score = np.zeros(valid.shape, np.float32)
        for a, weight in zip(arrays, w):
            v = a[valid]
            med = float(np.median(v))
            scale = float(np.percentile(v, 98) - np.percentile(v, 2))
            if scale <= 0:
                scale = float(np.ptp(v))
            if scale > 0:
                score += weight * ((a - med) / scale)
        if mode == 'low':
            score = -score
        center = float(np.median(score[sl][good]))
        bg = float(np.percentile(score[valid], percentile))
        if center <= bg:
            # Anomaly tolerance (often 85%) has different semantics from RMS
            # similarity. Cap the fallback at the normal 15% starting value.
            fallback_tol = min(tolerance, 0.15)
            if diagnostics is not None:
                diagnostics['fallback_tolerance'] = fallback_tol
            return grow_prepared(
                bands, ws, valid, seed, fallback_tol, radius, links
            )
        # 0%: seed level; 100%: background. All stronger pixels are eligible.
        threshold = center - tolerance * (center - bg)
        eligible = score >= threshold
    elif mode == 'relative':
        d2 = np.zeros(valid.shape, np.float32)
        for a, weight in zip(arrays, w):
            center = float(np.median(a[sl][good]))
            v = a[valid]
            floor = max(
                float(np.percentile(np.abs(v), 50)) * 0.1,
                float(np.percentile(v, 98) - np.percentile(v, 2)) * 0.01,
                1e-12,
            )
            scale = max(abs(center), floor)
            d2 += weight * ((a - center) / scale) ** 2
        eligible = d2 <= tolerance**2
    elif mode == 'composition':
        if len(arrays) < 2:
            raise ValueError(
                text(
                    'Compositional mode requires at least two positive '
                    'channels.'
                )
            )
        # Scale each channel by a fixed robust positive reference before
        # comparing proportions.
        comp = []
        for a in arrays:
            v = a[valid]
            if np.any(v < 0):
                raise ValueError(
                    text(
                        'Compositional mode requires nonnegative channels. '
                        'Use relative similarity for signed data.'
                    )
                )
            pos = v[v > 0]
            if not pos.size:
                raise ValueError(
                    text('A compositional channel has no positive values.')
                )
            comp.append(np.maximum(a, 0) / max(float(np.median(pos)), 1e-12))
        total = np.sum(comp, axis=0)
        ok = valid & (total > 0)
        if not ok[seed]:
            raise ValueError(text('The channel sum at the seed is zero.'))
        d2 = np.zeros(valid.shape, np.float32)
        good = good & ok[sl]
        for a, weight in zip(comp, w):
            z = np.divide(a, total, out=np.zeros_like(a), where=total > 0)
            center = float(np.median(z[sl][good]))
            d2 += weight * (z - center) ** 2
        eligible = ok & (d2 <= tolerance**2)
    else:
        raise ValueError(text('Unknown selection mode.'))
    marker = np.zeros_like(valid)
    marker[seed] = True
    return reachable(valid & (eligible | marker), seed, links)


def expanded_history(history, shape, row_offset, col_offset):
    """
    Copy all packed snapshots into a larger, aligned grid; keep undo and redo.
    """
    h = MaskHistory(shape, history.limit)
    h.states = []
    h.index = history.index
    nr, nc = history.shape
    if (
        min(row_offset, col_offset) < 0
        or row_offset + nr > shape[0]
        or col_offset + nc > shape[1]
    ):
        raise ValueError(
            text('The new window does not contain the previous window.')
        )
    for state in history.states:
        old = np.unpackbits(state, count=nr * nc).reshape(history.shape)
        arr = np.zeros(shape, bool)
        arr[row_offset: row_offset + nr, col_offset: col_offset + nc] = old
        h.states.append(np.packbits(arr.ravel()))
    h.anchor_states = [
        (
            None
            if a is None
            else tuple((r + row_offset, c + col_offset) for r, c in a)
        )
        for a in history.anchor_states
    ]
    return h
