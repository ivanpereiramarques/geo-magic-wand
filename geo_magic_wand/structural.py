"""
Vector contact replacement using original line vertices; conservative
validation.
"""

import logging

from .i18n import text
import numpy as np
from qgis.core import QgsGeometry, QgsPointXY, QgsWkbTypes
from .compat import GEOMETRY, WKB
from .advanced import project_line, densify_ring, splice_arc, auto_arcs


def coords(points):
    return np.array([(p.x(), p.y()) for p in points], float)


def points(a):
    return [QgsPointXY(float(x), float(y)) for x, y in a]


def line_parts(lines):
    result = []
    for g in lines:
        if QgsWkbTypes.geometryType(g.wkbType()) != GEOMETRY.LineGeometry:
            continue
        for line in (
            g.asMultiPolyline() if g.isMultipart() else [g.asPolyline()]
        ):
            if len(line) > 1:
                result.append(coords(line))
    return result


def polygons(g):
    return g.asMultiPolygon() if g.isMultipart() else [g.asPolygon()]


def candidate(g, pi, ri, newring):
    ps = polygons(g)
    ps[pi][ri] = points(newring)
    x = (
        QgsGeometry.fromMultiPolygonXY(ps)
        if g.isMultipart()
        else QgsGeometry.fromPolygonXY(ps[0])
    )
    if x.isEmpty() or not x.isGeosValid() or x.area() <= 0:
        return None
    return x


def rings(g, tol, res):
    for i, poly in enumerate(polygons(g)):
        for j, ring in enumerate(poly):
            if len(ring) < 4:
                continue
            yield i, j, densify_ring(
                coords(ring), max(0.01, min(tol / 2, res))
            )


def automatic_exact(g, lines, tol, res, accept):
    """
    At most one continuous arc per line part per pass; keep valid improvements.
    """
    if tol <= 0:
        return g, 0
    count = 0
    for line in line_parts(lines):
        options = []
        for pi, ri, ring in rings(g, tol, res):
            for a, b, length in auto_arcs(ring, line, tol):
                options.append((length, pi, ri, ring, a, b))
        for _, pi, ri, ring, a, b in sorted(options, key=lambda t: -t[0])[:12]:
            try:
                out = candidate(g, pi, ri, splice_arc(ring, line, a, b))
            except ValueError:
                continue
            if out is not None and accept(out):
                # Reject wild deviations even if the polygon is formally valid.
                change = g.symDifference(out)
                if change.isEmpty() or change.area() > tol * (
                    g.length() + out.length()
                ):
                    continue
                if (
                    out.difference(g.buffer(tol + res * 0.01, 5)).area() > 1e-5
                    or g.difference(out.buffer(tol + res * 0.01, 5)).area()
                    > 1e-5
                ):
                    continue
                g = out
                count += 1
                break
    return g, count


def manual_exact(g, lines, anchors, tol, res, accept):
    if tol <= 0:
        raise ValueError(text('Set a positive structural tolerance.'))
    a, b = anchors
    choices = []
    for pi, ri, ring in rings(g, tol, res):
        da = np.linalg.norm(ring - a, axis=1)
        db = np.linalg.norm(ring - b, axis=1)
        i = int(da.argmin())
        j = int(db.argmin())
        if i == j or max(da[i], db[j]) > tol:
            continue
        for line in line_parts(lines):
            d1, s1, _ = project_line(ring[i], line)
            d2, s2, _ = project_line(ring[j], line)
            if max(d1, d2) > tol or abs(s1 - s2) < 1e-8:
                continue
            for start, end in [(i, j), (j, i)]:
                arc = ring[
                    np.arange(start, start + (end - start) % len(ring) + 1)
                    % len(ring)
                ]
                # Prefer the arc closest to the selected structural segment.
                sample = arc[:: max(1, len(arc) // 40)]
                distances = [project_line(p, line)[0] for p in sample]
                if max(distances) > 2 * tol:
                    continue
                choices.append(
                    (
                        d1 + d2 + float(np.mean(distances)),
                        pi,
                        ri,
                        ring,
                        line,
                        start,
                        end,
                    )
                )
    for _, pi, ri, ring, line, i, j in sorted(choices, key=lambda t: t[0]):
        try:
            out = candidate(g, pi, ri, splice_arc(ring, line, i, j))
        except ValueError:
            continue
        if out is not None and accept(out):
            return out
    raise ValueError(
        text(
            'Could not safely snap this segment. Choose two boundary points '
            'near the same structure or adjust the tolerance.'
        )
    )


def _polygon_parts(g):
    """
    Flatten polygonal output from GEOS without keeping line/point fragments.
    """
    if g.isEmpty():
        return []
    kind = QgsWkbTypes.geometryType(g.wkbType())
    if kind == GEOMETRY.PolygonGeometry and not g.isMultipart():
        return [g]
    return (
        [
            p
            for child in g.asGeometryCollection()
            for p in _polygon_parts(child)
        ]
        if kind == GEOMETRY.PolygonGeometry
        or QgsWkbTypes.flatType(g.wkbType()) == WKB.GeometryCollection
        else []
    )


def _boundary_lines(g):
    return [
        QgsGeometry.fromPolylineXY(ring)
        for poly in polygons(g)
        for ring in poly
        if len(ring) > 3
    ]


def _crosses_local(g, lines, eps):
    inner = g.buffer(-eps, 5)
    return not inner.isEmpty() and any(
        structure_line.intersects(inner)
        and structure_line.intersection(inner).length() > eps
        for structure_line in lines
    )


def recover_barrier_faces(g, gap, lines, tol, res):
    """
    Recover only the cells lost to the raster barrier, using noded vector
    faces.

    Return disjoint polygon features (shared edges are not dissolved) and
    diagnostics. No raster selection or other unselected cells are changed.
    Open/dangling lines that do not partition the candidate keep the original
    gap rather than inventing a structural continuation.
    """
    original = _polygon_parts(g)
    if tol <= 0 or gap.isEmpty() or not lines:
        return original, 0, 0
    eps = max(0.001, res * 1e-6)
    area_eps = max(1e-8, eps * eps)
    # Buffer limits displacement, gap limits additions to burned structural
    # cells.
    candidate = g.combine(gap.intersection(g.buffer(tol, 8)))
    if candidate.isEmpty() or not candidate.isGeosValid():
        return original, 0, 1
    output = []
    adjusted = 0
    unresolved = 0
    for part in _polygon_parts(candidate):
        base = g.intersection(part)
        if base.isEmpty() or base.area() <= area_eps:
            continue
        if part.difference(base).area() <= area_eps:
            output.extend(_polygon_parts(base))
            continue
        refs = [line for line in lines if line.intersects(part)]
        if not refs:
            output.extend(_polygon_parts(base))
            continue
        # Node the complete source lines with the polygon boundary in ONE GEOS
        # operation. Clipping first generates floating-point endpoints that may
        # miss the boundary by a few ULPs, leaving the strip unpartitioned.
        network = _boundary_lines(part) + refs
        network = [x for x in network if not x.isEmpty() and x.length() > eps]
        noded = QgsGeometry.unaryUnion(network)
        faces = _polygon_parts(QgsGeometry.polygonize([noded]))
        chosen = []
        local_count = 0
        local_unresolved = 0
        for face in faces:
            if face.area() <= area_eps:
                continue
            # Ignore faces representing holes or exterior regions.
            if face.difference(part).area() > max(
                area_eps, face.area() * 1e-9
            ):
                continue
            overlap = face.intersection(base)
            if overlap.area() <= area_eps:
                continue
            # Only recover a face if its boundary genuinely follows a
            # structure.
            bd = QgsGeometry.unaryUnion(_boundary_lines(face))
            shared = sum(
                bd.intersection(line.buffer(eps, 5)).length() for line in refs
            )
            if (
                shared <= eps
                or _crosses_local(face, refs, eps)
                or not face.isGeosValid()
            ):
                chosen.extend(_polygon_parts(overlap))
                local_unresolved += 1
            else:
                chosen.append(face)
                if face.difference(overlap).area() > area_eps:
                    local_count += 1
        if not chosen:
            output.extend(_polygon_parts(base))
            unresolved += 1
            continue
        covered = QgsGeometry.unaryUnion(chosen)
        # Never delete a portion of the already selected area.
        if base.difference(covered).area() > max(area_eps, base.area() * 1e-9):
            output.extend(_polygon_parts(base))
            unresolved += 1
            continue
        output.extend(chosen)
        adjusted += local_count
        unresolved += local_unresolved
    if not output:
        return original, 0, 1
    return output, adjusted, unresolved


def recover_barrier_cells(
    base, gap, lines, tol, res, grid, mask, strip, blocked=None
):
    """Local vector partition of burned cells, then retain original fault edges
    wherever they actually divide the restored polygon. A fully surrounded
    dangling tip is restored as an internal structure, without extrapolation.
    """
    from qgis.core import QgsSpatialIndex, QgsFeature, QgsRectangle

    x0, y0, x1, y1, nx, ny, _ = grid
    eps = max(1e-7, res * 1e-8)
    ae = eps * res
    originals = _polygon_parts(base)
    if blocked is None:
        blocked = strip
    if not originals or not strip.any() or tol <= 0:
        return originals, 0, 0, 0.0
    idx = QgsSpatialIndex()
    segments = {}
    fid = 0
    # Index original individual segments, including their untrimmed endpoints.
    for line in line_parts(lines):
        for a, b in zip(line[:-1], line[1:]):
            if np.linalg.norm(b - a) <= eps:
                continue
            seg = QgsGeometry.fromPolylineXY(points([a, b]))
            f = QgsFeature()
            f.setId(fid)
            f.setGeometry(seg)
            idx.addFeature(f)
            segments[fid] = seg
            fid += 1
    if not segments:
        return originals, 0, int(strip.sum()), 0.0

    def refs(rect):
        return [segments[i] for i in idx.intersects(rect)]

    def cellxy(r, c):
        return x0 + (c + 0.5) * res, y1 - (r + 0.5) * res

    # A genuine terminal endpoint inside a cell is not a partition. If the
    # ordinary cells around it are all selected, restore the cell as part of
    # the same unit. Never infer an extension or fill an ambiguous outer edge.
    # Index endpoint candidates by cell, checking connectivity against local
    # source segments so a junction is not mistaken for a free end.
    tips = {}
    for line in line_parts(lines):
        if np.linalg.norm(line[0] - line[-1]) <= eps:
            continue
        for xy in (line[0], line[-1]):
            x, y = map(float, xy)
            r = int(np.floor((y1 - y) / res))
            c = int(np.floor((x - x0) / res))
            if 0 <= r < ny and 0 <= c < nx and strip[r, c]:
                # Endpoint on the grid edge is already handled by normal
                # partitioning.
                if (
                    min(
                        x - (x0 + c * res),
                        x0 + (c + 1) * res - x,
                        y - (y1 - (r + 1) * res),
                        y1 - r * res - y,
                    )
                    <= eps
                ):
                    continue
                tips.setdefault((r, c), []).append((x, y))

    def free_tip(r, c, local):
        for x, y in tips.get((r, c), []):
            # An endpoint on another segment (including a T junction) is not
            # free.
            incident = 0
            for segment in local:
                a, b = coords(segment.asPolyline())
                v = b - a
                q = np.array([x, y]) - a
                t = np.clip(np.dot(q, v) / np.dot(v, v), 0.0, 1.0)
                if np.linalg.norm(q - t * v) <= eps:
                    incident += 1
            if incident == 1:
                return True
        return False

    def surrounded(r, c):
        if not (0 < r < ny - 1 and 0 < c < nx - 1):
            return False
        # Require at least two edge-adjacent ordinary cells and no unselected
        # ordinary cell in the immediate 8-neighbour ring. NoData and other
        # excluded cells are unselected; they therefore cannot justify filling.
        cardinal = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        if sum(not blocked[rr, cc] for rr, cc in cardinal) < 2:
            return False
        ordinary = [
            (rr, cc)
            for rr in range(r - 1, r + 2)
            for cc in range(c - 1, c + 2)
            if (rr, cc) != (r, c) and not blocked[rr, cc]
        ]
        return bool(ordinary) and all(mask[rr, cc] for rr, cc in ordinary)

    additions = []
    recovered = 0
    unresolved = 0
    for r, c in np.argwhere(strip):
        x, y = cellxy(r, c)
        rect = QgsRectangle(
            x0 + c * res, y1 - (r + 1) * res, x0 + (c + 1) * res, y1 - r * res
        )
        cell = QgsGeometry.fromRect(rect)
        local = refs(rect)
        local = [segment for segment in local if segment.intersects(cell)]
        if not local:
            unresolved += 1
            continue
        net = QgsGeometry.unaryUnion(_boundary_lines(cell) + local)
        faces = [
            f
            for f in _polygon_parts(QgsGeometry.polygonize([net]))
            if f.area() > ae and f.difference(cell).area() <= ae
        ]
        if not faces:
            unresolved += 1
            continue
        if abs(sum(f.area() for f in faces) - cell.area()) > max(
            ae, cell.area() * 1e-8
        ):
            unresolved += 1
            continue
        # Same-side nearest ordinary pixel. Barrier pixels cannot be sources.
        # A free tip can be internal to a selected unit; recover only if
        # surrounded.
        neighbors = []
        for rr in range(max(0, r - 2), min(ny, r + 3)):
            for cc in range(max(0, c - 2), min(nx, c + 3)):
                if blocked[rr, cc]:
                    continue
                xx, yy = cellxy(rr, cc)
                neighbors.append((xx, yy, bool(mask[rr, cc])))
        box = QgsRectangle(x - 3 * res, y - 3 * res, x + 3 * res, y + 3 * res)
        nearby = refs(box)
        got = False
        bad = False
        for face in faces:
            if _crosses_local(face, local, eps):
                if free_tip(r, c, local) and surrounded(r, c):
                    additions.append(face)
                    got = True
                else:
                    bad = True
                continue
            p = face.pointOnSurface().asPoint()
            px, py = p.x(), p.y()
            ordered = sorted(
                neighbors,
                key=lambda a: ((a[0] - px) ** 2 + (a[1] - py) ** 2, a[2]),
            )
            selected = False
            found = False
            for xx, yy, is_selected in ordered:
                path = QgsGeometry.fromPolylineXY(
                    [QgsPointXY(px, py), QgsPointXY(xx, yy)]
                )
                if any(path.intersects(seg) for seg in nearby):
                    continue
                selected = is_selected
                found = True
                break
            if not found:
                bad = True
                continue
            if selected:
                additions.append(face)
                got = True
        recovered += int(got)
        unresolved += int(bad)
    if not additions:
        return originals, 0, unresolved, 0.0
    # Clip to the permitted barrier strip and the specified displacement only.
    fill = (
        QgsGeometry.unaryUnion(additions)
        .intersection(gap)
        .intersection(base.buffer(tol, 8))
    )
    combined = base.combine(fill)
    if combined.isEmpty() or not combined.isGeosValid():
        return originals, 0, unresolved + 1, 0.0
    # Split only where the source network actually partitions the new geometry.
    # An internal/dangling fault must not create an artificial extra contact.
    output = []
    for part in _polygon_parts(combined):
        relevant = [
            structure_line
            for structure_line in lines
            if structure_line.intersects(part)
        ]
        if not relevant:
            output.append(part)
            continue
        net = QgsGeometry.unaryUnion(_boundary_lines(part) + relevant)
        faces = [
            f
            for f in _polygon_parts(QgsGeometry.polygonize([net]))
            if f.area() > ae
            and f.difference(part).area() <= max(ae, f.area() * 1e-9)
        ]
        if faces:
            cover = QgsGeometry.unaryUnion(faces)
            if part.difference(cover).area() <= max(
                ae, part.area() * 1e-9
            ) and abs(sum(f.area() for f in faces) - part.area()) <= max(
                ae, part.area() * 1e-9
            ):
                output.extend(faces)
                continue
        output.append(part)
    if not output:
        return originals, 0, unresolved + 1, 0.0
    length = 0.0
    # Report actual coincident boundary length, not merely recovered pixels.
    for p in output:
        boundary = QgsGeometry.unaryUnion(_boundary_lines(p))
        for line in lines:
            if boundary.intersects(line.buffer(eps, 5)):
                length += boundary.intersection(line.buffer(eps, 5)).length()
    return output, recovered, unresolved, length


def finish_components(raw, simplify, iterations, polygon_only):
    """
    Independent finish with a local fallback, preserving successful islands.
    """
    parts = []
    failed = 0
    for part in _polygon_parts(raw):
        try:
            out = QgsGeometry(part)
            if simplify:
                out = polygon_only(out.simplify(float(simplify)))
            if iterations:
                out = polygon_only(out.smooth(int(iterations), 0.25))
            if out.isEmpty() or not out.isGeosValid() or out.area() <= 0:
                raise ValueError(text('Invalid finished geometry'))
            parts.append(out)
        except Exception:
            parts.append(part)
            failed += 1
    if not parts:
        return raw, failed
    out = polygon_only(QgsGeometry.unaryUnion(parts))
    if out.isEmpty() or not out.isGeosValid():
        return raw, len(parts)
    return out, failed


def protect_finish(raw, finished, lines, res, polygon_only):
    """Revert only added patches which invade an original vector barrier.

    A line already inside the raw polygon (e.g. an open fault tip) is not
    sufficient to reject finishing elsewhere. The raw burned strip is restored
    separately by recover_barrier_cells. Never add any area here.
    """
    if not lines or finished.isEmpty():
        return finished, 0
    eps = max(1e-7, float(res) * 1e-8)
    added = polygon_only(finished.difference(raw))
    if added.isEmpty():
        return finished, 0
    # Spatial index keeps local tests manageable on large geological maps.
    from qgis.core import QgsSpatialIndex, QgsFeature

    idx = QgsSpatialIndex()
    refs = {}
    for i, line in enumerate(lines):
        if line.isEmpty():
            continue
        f = QgsFeature()
        f.setId(i)
        f.setGeometry(line)
        idx.addFeature(f)
        refs[i] = line
    bad = []
    for patch in _polygon_parts(added):
        # A touch at a single point is not a crossing. Reject a connected
        # added patch if any positive-length portion invades the fault.
        for i in idx.intersects(patch.boundingBox()):
            line = refs[i]
            if (
                line.intersects(patch)
                and line.intersection(patch).length() > eps
            ):
                bad.append(patch)
                break
    if not bad:
        return finished, 0
    out = polygon_only(finished.difference(QgsGeometry.unaryUnion(bad)))
    if out.isEmpty() or not out.isGeosValid():
        return raw, len(bad)
    return out, len(bad)


def finish_exact_faces(
    parts, collar, simplify, iterations, res, polygon_only, post=None
):
    """
    Finish free boundaries without reverting a whole face on local conflicts.

    Original faces are reserved throughout, so no new finish can occupy a
    neighboring face. Previously accepted finishes also reserve their added
    area. The recovered structural collar is immutable. If a complete finish is
    disconnected or invalid, apply its connected difference patches one at a
    time, accepting only valid single-face results.
    """
    from qgis.core import QgsSpatialIndex, QgsFeature

    raw = [p for part in parts for p in _polygon_parts(part)]
    ae = max(1e-8, float(res) ** 2 * 1e-10)
    raw_idx = QgsSpatialIndex()
    done_idx = QgsSpatialIndex()
    out = []
    local = 0
    for i, p in enumerate(raw):
        f = QgsFeature()
        f.setId(i)
        f.setGeometry(p)
        raw_idx.addFeature(f)
    for i, p in enumerate(raw):
        current = QgsGeometry(p)
        locked = (
            p.intersection(collar) if not collar.isEmpty() else QgsGeometry()
        )

        def valid(g):
            if (
                g.isEmpty()
                or not g.isGeosValid()
                or g.area() <= ae
                or len(_polygon_parts(g)) != 1
            ):
                return False
            if not collar.isEmpty():
                q = g.intersection(collar)
                if (
                    locked.difference(q).area() + q.difference(locked).area()
                    > ae
                ):
                    return False
            return True

        try:
            goal = QgsGeometry(p)
            if simplify:
                goal = polygon_only(goal.simplify(float(simplify)))
            if iterations:
                goal = polygon_only(goal.smooth(int(iterations), 0.25))
            if post is not None:
                goal = post(goal)
            if goal.isEmpty():
                raise ValueError(text('Empty finished geometry'))
            # Never modify the recovered structural band, including filled
            # tips.
            if not collar.isEmpty() and goal.intersects(collar):
                goal = polygon_only(goal.difference(collar))
            if not locked.isEmpty():
                goal = polygon_only(goal.combine(locked))
            # Limit only additions. Removing original area cannot create an
            # overlap.
            plus = polygon_only(goal.difference(p))
            minus = polygon_only(p.difference(goal))
            if not plus.isEmpty():
                neighbors = [
                    raw[j]
                    for j in raw_idx.intersects(plus.boundingBox())
                    if j != i
                ]
                neighbors.extend(
                    out[j] for j in done_idx.intersects(plus.boundingBox())
                )
                if neighbors:
                    clipped = polygon_only(
                        plus.difference(QgsGeometry.unaryUnion(neighbors))
                    )
                    if plus.area() - clipped.area() > ae:
                        local += 1
                    plus = clipped
            whole = QgsGeometry(p)
            if not minus.isEmpty():
                whole = polygon_only(whole.difference(minus))
            if not plus.isEmpty():
                whole = polygon_only(whole.combine(plus))
            if valid(whole):
                current = whole
            else:
                local += 1
                # Corner smoothing normally creates many separate triangular
                # differences. Reject only a patch that would break topology.
                # Additions first can maintain bridges during later removals.
                for add, patches in (
                    (True, _polygon_parts(plus)),
                    (False, _polygon_parts(minus)),
                ):
                    pending = sorted(patches, key=lambda a: -a.area())
                    for attempt in range(2):
                        retry = []
                        for patch in pending:
                            if patch.area() <= ae:
                                continue
                            try:
                                trial = polygon_only(
                                    current.combine(patch)
                                    if add
                                    else current.difference(patch)
                                )
                                if valid(trial):
                                    current = trial
                                else:
                                    retry.append(patch)
                            except Exception:
                                retry.append(patch)
                        if len(retry) == len(pending) or not retry:
                            break
                        pending = retry
        except Exception:
            local += 1
        out.append(current)
        f = QgsFeature()
        f.setId(i)
        f.setGeometry(current)
        done_idx.addFeature(f)
    return out, local


def soften_junctions(
    parts, lines, res, polygon_only, area=None, occupied=None
):
    """
    Remove grid teeth at fault/free-boundary junctions after protected finish.

    The exact structural arc and its endpoints are fixed. Only the short free
    arc adjacent to a junction is replaced, with a bounded quadratic
    transition. Reject any change in structural coverage, topology, or
    protected area. No global tangency requirement: geological contacts can
    meet at any angle.
    """
    from qgis.core import QgsSpatialIndex, QgsFeature

    if not parts or not lines or res <= 0:
        return parts, 0
    eps = max(1e-7, res * 1e-7)
    ae = max(1e-7, res * res * 1e-9)
    maxrun = 2.5 * res
    maxshift = 0.65 * res
    idx = QgsSpatialIndex()
    refs = {}
    for i, structure_line in enumerate(lines):
        if structure_line.isEmpty():
            continue
        f = QgsFeature()
        f.setId(i)
        f.setGeometry(structure_line)
        idx.addFeature(f)
        refs[i] = structure_line
    out = list(parts)
    done = 0
    faceidx = QgsSpatialIndex()
    for i, p in enumerate(out):
        f = QgsFeature()
        f.setId(i)
        f.setGeometry(p)
        faceidx.addFeature(f)
    for pi, original in enumerate(parts):
        # Query within an expanded bound; all edits are inside this envelope.
        searchbox = original.buffer(maxrun, 4).boundingBox()
        localrefs = [refs[j] for j in idx.intersects(searchbox)]
        if not localrefs:
            continue
        network = QgsGeometry.unaryUnion(localrefs)
        nearline = network.buffer(eps, 5)
        current = out[pi]
        for ri in range(len(polygons(current)[0])):
            ring = coords(polygons(current)[0][ri])[:-1]
            if len(ring) < 5:
                continue
            # Mark only edges actually coincident with a fault, not nearby
            # edges.
            fixed = []
            for a, b in zip(ring, np.roll(ring, -1, axis=0)):
                length = float(np.linalg.norm(b - a))
                if length <= eps:
                    fixed.append(False)
                    continue
                edge = QgsGeometry.fromPolylineXY(points([a, b]))
                fixed.append(
                    edge.difference(nearline).length() <= eps * 2
                    and length > eps * 4
                )
            fixed = np.array(fixed, bool)
            if not fixed.any() or fixed.all():
                continue
            junctions = [
                (ring[k].copy(), 1 if fixed[k - 1] else -1)
                for k in range(len(ring))
                if fixed[k - 1] != fixed[k]
            ]
            for anchor, direction in junctions:
                try:
                    r = coords(polygons(current)[0][ri])[:-1]
                    n = len(r)
                    k = int(np.linalg.norm(r - anchor, axis=1).argmin())
                    if np.linalg.norm(r[k] - anchor) > eps:
                        continue
                    # Follow the free arc only; stop before another fixed edge.
                    path = [r[k]]
                    end = k
                    length = 0.0
                    for step in range(1, n - 1):
                        j = (k + direction * step) % n
                        a = path[-1]
                        b = r[j]
                        d = float(np.linalg.norm(b - a))
                        if d <= eps:
                            break
                        edge = QgsGeometry.fromPolylineXY(points([a, b]))
                        if edge.intersection(nearline).length() >= d - eps * 2:
                            break
                        if length + d > maxrun:
                            break
                        path.append(b)
                        length += d
                        end = j
                    if len(path) < 3 or length < 0.4 * res:
                        continue
                    # A free vertex may touch another structure at a single
                    # point.
                    # Do not replace across such a junction.
                    if any(
                        QgsGeometry.fromPolylineXY(points([a, b]))
                        .intersection(nearline)
                        .length()
                        > eps * 4
                        for a, b in zip(path[1:-1], path[2:])
                    ):
                        continue
                    path = np.asarray(path)
                    a, b = path[0], path[-1]
                    chord = b - a
                    d = np.linalg.norm(chord)
                    if d < 0.25 * res:
                        continue
                    # Only edit an actual small deviation, not an already
                    # straight arc.
                    t = np.clip(((path - a) @ chord) / (d * d), 0, 1)
                    deviation = float(
                        np.max(
                            np.linalg.norm(
                                path - (a + t[:, None] * chord), axis=1
                            )
                        )
                    )
                    if deviation < 0.045 * res or deviation > maxshift:
                        continue
                    # The tangent at the FREE anchor follows the following
                    # edge;
                    # the junction on the fault stays fixed, with no forced
                    # angle.
                    v = r[(end + direction) % n] - b
                    vn = np.linalg.norm(v)
                    if vn <= eps:
                        continue
                    tangent = v / vn
                    control = b - tangent * min(d * 0.35, 0.6 * res)
                    if np.dot(control - a, chord) <= 0:
                        control = (a + b) / 2
                    u = np.linspace(
                        0, 1, max(4, int(np.ceil(d / (0.15 * res))) + 1)
                    )[:, None]
                    curve = (
                        (1 - u) ** 2 * a
                        + 2 * u * (1 - u) * control
                        + u * u * b
                    )
                    if direction == 1:
                        tail = r[
                            np.arange(end + 1, end + 1 + (k - end - 1) % n) % n
                        ]
                        new = np.vstack([curve, tail, a])
                    else:
                        tail = r[
                            np.arange(k + 1, k + 1 + (end - k - 1) % n) % n
                        ]
                        new = np.vstack([curve[::-1], tail, b])
                    trial = candidate(current, 0, ri, new)
                    if trial is None or len(polygons(trial)[0]) != len(
                        polygons(current)[0]
                    ):
                        continue
                    oldarc = QgsGeometry.fromPolylineXY(points(path))
                    newarc = QgsGeometry.fromPolylineXY(points(curve))
                    if (
                        oldarc.difference(newarc.buffer(maxshift, 8)).length()
                        > eps
                        or newarc.difference(
                            oldarc.buffer(maxshift, 8)
                        ).length()
                        > eps
                    ):
                        continue
                    added = trial.difference(current)
                    removed = current.difference(trial)
                    if added.area() + removed.area() <= ae:
                        continue
                    # All modifications must be local to the replaced free arc.
                    region = oldarc.buffer(maxshift, 8)
                    if (
                        added.difference(region).area()
                        + removed.difference(region).area()
                        > ae
                    ):
                        continue
                    if area is not None and added.difference(area).area() > ae:
                        continue
                    if (
                        occupied is not None
                        and added.intersection(occupied).area() > ae
                    ):
                        continue
                    # Protect both actual contact segments and internal open
                    # tips.
                    before = QgsGeometry.unaryUnion(
                        _boundary_lines(current)
                    ).buffer(eps, 5)
                    after = QgsGeometry.unaryUnion(
                        _boundary_lines(trial)
                    ).buffer(eps, 5)
                    oldcontact = network.intersection(before)
                    newcontact = network.intersection(after)
                    if (
                        oldcontact.difference(newcontact).length()
                        + newcontact.difference(oldcontact).length()
                        > eps * 12
                    ):
                        continue
                    if (
                        network.intersection(added.buffer(-eps, 5)).length()
                        > eps
                        or network.intersection(
                            removed.buffer(-eps, 5)
                        ).length()
                        > eps
                    ):
                        continue
                    # Preserve membership immediately around internal
                    # structures,
                    # apart from the already fixed contact endpoint.
                    if (
                        network.intersection(removed).length() > eps * 8
                        or network.intersection(added).length() > eps * 8
                    ):
                        continue
                    if any(
                        added.intersection(out[j]).area() > ae
                        or added.intersection(parts[j]).area() > ae
                        for j in faceidx.intersects(searchbox)
                        if j != pi
                    ):
                        continue
                    current = trial
                    done += 1
                except (ValueError, FloatingPointError) as error:
                    logging.getLogger(__name__).warning(
                        "Cannot smooth junction at %s (face %d, ring %d): %s",
                        anchor,
                        pi,
                        ri,
                        error,
                    )
        out[pi] = current
    return out, done
