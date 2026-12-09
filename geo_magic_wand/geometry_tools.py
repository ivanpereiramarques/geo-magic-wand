"""
Pure numerical helpers for editing masks and inspecting raw raster values.
"""

from .i18n import text
import numpy as np
from scipy import ndimage as ndi
from .engine import CROSS

SCALES = {
    10000: (5, 0.04, 0.02),
    25000: (12.5, 0.25, 0.125),
    50000: (25, 1, 0.5),
    100000: (50, 4, 2),
    250000: (125, 25, 12.5),
    500000: (250, 100, 50),
}


def cut_keep(mask, cut, seed):
    """Cut one connected component; keep the clicked side and other islands."""
    mask = np.asarray(mask, bool)
    cut = np.asarray(cut, bool)
    if mask.shape != cut.shape:
        raise ValueError(text('Incompatible cut mask.'))
    r, c = seed
    if (
        not (0 <= r < mask.shape[0] and 0 <= c < mask.shape[1])
        or not mask[r, c]
        or cut[r, c]
    ):
        raise ValueError(
            text('Click inside the side to keep, away from the cut line.')
        )
    original, _ = ndi.label(mask, structure=CROSS)
    body = original == original[r, c]
    parts, n = ndi.label(body & ~cut, structure=CROSS)
    if n < 2:
        raise ValueError(
            text(
                'The line did not split this body. Draw across the polygon '
                'from edge to edge.'
            )
        )
    keep = parts == parts[r, c]
    # Give cut pixels to their nearest surviving side, avoiding a deliberate
    # pixel gap.
    nearest = ndi.distance_transform_edt(
        parts == 0, return_distances=False, return_indices=True
    )
    keep |= body & cut & (parts[tuple(nearest)] == parts[r, c])
    return (mask & ~body) | keep


def stats_rows(arrays, names, mask):
    rows = []
    for a, name in zip(arrays, names):
        x = np.asarray(a)[mask & np.isfinite(a)]
        if not x.size:
            rows.append((name, 0, None, None, None, None, None, None))
            continue
        p10, med, p90 = np.percentile(x, [10, 50, 90])
        rows.append(
            (
                name,
                int(x.size),
                float(x.min()),
                float(p10),
                float(med),
                float(x.mean(dtype=np.float64)),
                float(p90),
                float(x.max()),
            )
        )
    return rows
