"""
Partition polygons by original vector lines, without a raster exclusion strip.

QGIS/GEOS nodes the original linework with the polygon rings before
polygonizing. No extrapolation of dangling lines. Partitioning is performed
twice: once to identify the clicked face(s), and once after cartographic
finishing.
"""

from .i18n import text
from qgis.core import QgsGeometry
from .structural import _polygon_parts, _boundary_lines


def partition(body, lines, res):
    """
    Return (original polygon component, faces) pairs; fail closed on bad cuts.
    """
    ae = max(1e-8, float(res) ** 2 * 1e-10)
    result = []
    for part in _polygon_parts(body):
        relevant = [line for line in lines if line.intersects(part)]
        if not relevant:
            result.append((part, [part]))
            continue
        net = QgsGeometry.unaryUnion(_boundary_lines(part) + relevant)
        if net.isEmpty():
            raise ValueError(text('Could not connect the structural network.'))
        faces = []
        for f in _polygon_parts(QgsGeometry.polygonize([net])):
            if f.area() <= ae:
                continue
            # GEOS may also polygonize holes or exterior closed linework.
            if f.difference(part).area() > max(ae, f.area() * 1e-9):
                continue
            if not f.isGeosValid():
                raise ValueError(text('Invalid structural face.'))
            faces.append(f)
        if not faces:
            raise ValueError(
                text('Could not split the geometry along the structure.')
            )
        if len(faces) == 1 and part.symDifference(faces[0]).area() <= max(
            ae, part.area() * 1e-9
        ):
            # Dangling lines do not cut a face; keep the original, no gap.
            result.append((part, [part]))
            continue
        cover = QgsGeometry.unaryUnion(faces)
        eps = max(ae, part.area() * 1e-9)
        if (
            cover.isEmpty()
            or part.symDifference(cover).area() > eps
            or sum(f.area() for f in faces) - cover.area() > eps
        ):
            raise ValueError(
                text(
                    'The structural partition leaves gaps or overlaps in the '
                    'polygon.'
                )
            )
        result.append((part, faces))
    return result


def clicked_faces(body, lines, point, res):
    """
    One seed selects one face of the connected candidate; no artificial tips.
    """
    eps = max(0.00001, res * 1e-7)
    if any(structure_line.distance(point) <= eps for structure_line in lines):
        raise ValueError(
            text(
                'Click slightly to one side of the structure, away from the '
                'line.'
            )
        )
    hits = [
        f
        for _, faces in partition(body, lines, res)
        for f in faces
        if f.intersects(point)
    ]
    if len(hits) != 1:
        raise ValueError(text('Could not uniquely identify the clicked side.'))
    return hits[0]


def finish_cut(body, raw, support, lines, res, centres=None, anchors=None):
    """
    Keep final faces with actual selected interior, not a touched fault pixel.

    `support` excludes all line-intersected cells but does not exclude these
    cells from the candidate itself. This resolves side choice without creating
    a gap. A cut is retained only where a face has support; unsplit components
    stay intact.
    """
    ae = max(1e-8, res**2 * 1e-8)
    out = []
    cuts = 0
    removed = 0
    ambiguous = 0
    partitions = partition(body, lines, res)
    if anchors is not None and len(anchors):
        # A positive click is authorization for one final face, not all faces
        # containing pixels from the temporary candidate. Open tips do not
        # create a face, so genuine paths around them remain possible.
        candidates = [f for _, faces in partitions for f in faces]
        chosen = set()
        for point in anchors:
            hits = [i for i, f in enumerate(candidates) if f.intersects(point)]
            if len(hits) > 1:
                raise ValueError(
                    text(
                        'Seed on the final structural boundary. Click '
                        'slightly to the desired side.'
                    )
                )
            if hits:
                chosen.add(hits[0])
                continue
            # Finishing can move an outer contact off a seed. Do not authorize
            # a different face across a fault merely because it is closer.
            # Prefer fail closed over an arbitrary cross-fault assignment.
            raise ValueError(
                text(
                    'Finishing excluded a selection point. Reduce '
                    'simplification or smoothing and recalculate.'
                )
            )
        out = [f for i, f in enumerate(candidates) if i in chosen]
        cuts = sum(len(fs) > 1 for _, fs in partitions)
        return out, cuts, len(candidates) - len(out), 0
    for part, faces in partitions:
        if len(faces) == 1:
            out.append(part)
            continue
        cuts += 1
        # Use positive interior area, not proximity to the structural line.
        eligible = [
            f
            for f in faces
            if (not support.isEmpty() and f.intersection(support).area() > ae)
            or (
                centres is not None
                and not centres.isEmpty()
                and f.intersects(centres)
            )
        ]
        if not eligible:
            # Entirely sub-cell-width components cannot reliably encode sides.
            # Use largest overlap with original selected mask; report
            # ambiguity.
            overlaps = [f.intersection(raw).area() for f in faces]
            eligible = [
                faces[max(range(len(faces)), key=lambda i: overlaps[i])]
            ]
            ambiguous += 1
        out.extend(eligible)
        removed += len(faces) - len(eligible)
    if not out:
        raise ValueError(text('Vector cutting left no selected faces.'))
    return out, cuts, removed, ambiguous


def authorized_network(body, support, lines, res, anchors):
    """Selected faces and the actual internal cut edges of a noded network."""
    parts, cuts, removed, _ = finish_cut(
        body, body, support, lines, res, anchors=anchors
    )
    allowed = QgsGeometry.unaryUnion(parts)
    if not cuts or not removed:
        return allowed, None, cuts, removed
    # Use the rejected faces' boundary, not a buffer of every line. This
    # excludes dangling structures and exterior edges from corner recovery.
    rejected = body.difference(allowed)
    if rejected.isEmpty():
        return allowed, None, cuts, removed
    a = QgsGeometry.unaryUnion(
        [
            boundary
            for f in _polygon_parts(allowed)
            for boundary in _boundary_lines(f)
        ]
    )
    b = QgsGeometry.unaryUnion(
        [
            boundary
            for f in _polygon_parts(rejected)
            for boundary in _boundary_lines(f)
        ]
    )
    edge = a.intersection(b)
    return allowed, edge, cuts, removed


def finish_independent_block(
    body,
    support,
    lines,
    res,
    anchors,
    finish,
    polygon_only,
    clip=None,
    junction_smooth=True,
):
    """Finish a graph component, then cut by ALL actual vector faces.

    The raw, finished and padded envelopes can have different intersections
    with the fault network. Use both finished and padded partitions, not just
    their union. A small corridor can recover sub-cell corners only along
    confirmed separating edges. Never extend a dangling fault artificially.
    """
    original_faces, _, _, _ = finish_cut(
        body, body, support, lines, res, anchors=anchors
    )
    original_allowed = QgsGeometry.unaryUnion(original_faces)
    forbidden = polygon_only(body.difference(original_allowed))
    eps = max(1e-8, res**2 * 1e-8)
    for factor in (1.0, 0.5, 0.25, 0.0):
        try:
            candidate = polygon_only(finish(body, factor))
            if candidate.isEmpty() or not candidate.isGeosValid():
                continue
            if anchors and any(not candidate.intersects(p) for p in anchors):
                continue
            envelope = polygon_only(QgsGeometry.unaryUnion([body, candidate]))
            # The original union cut alone is insufficient: smoothing may
            # hide a second cut or leave a scalloped edge short of a fault.
            allowed, _, cuts, removed = authorized_network(
                envelope, support, lines, res, anchors
            )
            direct, _, dc, dr = authorized_network(
                candidate, support, lines, res, anchors
            )
            proposed = polygon_only(
                candidate.intersection(allowed).intersection(direct)
            )
            if (
                not forbidden.isEmpty()
                and proposed.intersection(forbidden).area() > eps
            ):
                continue
            # Pad the envelope by one cell, so a line skirting the outline
            # can become a real partition. All lines are noded together,
            # including intersections; no infinite line extrapolation.
            padded = polygon_only(envelope.buffer(res * 1.1, 8))
            domain, edge, pc, pr = authorized_network(
                padded, support, lines, res, anchors
            )
            if (
                edge is not None
                and not edge.isEmpty()
                and edge.length() > res * 1e-6
            ):
                # A fault already reached by the smooth candidate does not
                # need a raster collar. In 0.6.14 adding that collar to every
                # cut reintroduced pixel teeth at otherwise clean junctions.
                le = max(1e-7, res * 1e-6)
                edge_zone = edge.buffer(le, 5)
                active = [
                    structure_line.intersection(edge_zone)
                    for structure_line in lines
                    if structure_line.intersection(edge_zone).length() > le * 4
                ]
                targets = [
                    a
                    for a in active
                    if candidate.intersection(a).length() <= le
                ]
                # Also recover a nearby missed intersection of two separating
                # edges, even if the candidate touches both lines elsewhere.
                for i, a in enumerate(active):
                    for b in active[i + 1:]:
                        j = a.intersection(b)
                        if (
                            not j.isEmpty()
                            and j.length() <= le
                            and not candidate.intersects(j)
                            and candidate.distance(j) <= res
                            and body.distance(j) <= res * 0.55
                        ):
                            targets.append(j)
                if not active and candidate.intersection(edge).length() <= le:
                    targets.append(edge)
                if targets:
                    target = QgsGeometry.unaryUnion(targets)
                    collar = polygon_only(
                        candidate.buffer(res, 12)
                        .intersection(body.buffer(res * 0.55, 12))
                        .intersection(target.buffer(res * 1.01, 12))
                    )
                    # Round the small recovered extension BEFORE cutting by
                    # the exact vector network; never round a structural edge.
                    recovered = polygon_only(
                        QgsGeometry.unaryUnion([candidate, collar])
                    )
                    if junction_smooth and factor and not recovered.isEmpty():
                        radius = res * 0.65 * factor
                        rounded = polygon_only(
                            recovered.buffer(radius, 12)
                            .buffer(-radius, 12)
                            .buffer(-radius, 12)
                            .buffer(radius, 12)
                        )
                        if not rounded.isEmpty() and rounded.isGeosValid():
                            addition = polygon_only(
                                recovered.difference(candidate)
                            )
                            if not addition.isEmpty():
                                local = addition.buffer(res * 2.0, 12)
                                trial = polygon_only(
                                    QgsGeometry.unaryUnion(
                                        [
                                            recovered.difference(local),
                                            rounded.intersection(local),
                                        ]
                                    )
                                )
                                if (
                                    not trial.isEmpty()
                                    and trial.isGeosValid()
                                    and all(
                                        trial.intersects(p)
                                        for p in anchors or []
                                    )
                                ):
                                    before = recovered.intersection(
                                        edge
                                    ).length()
                                    after = trial.intersection(edge).length()
                                    if after >= before - le:
                                        recovered = trial
                    # Do not reauthorize any portion of the original candidate
                    # already rejected by the independent direct/envelope cuts.
                    proposed = polygon_only(
                        QgsGeometry.unaryUnion(
                            [
                                recovered.intersection(proposed),
                                recovered.difference(candidate),
                            ]
                        ).intersection(domain)
                    )
                else:
                    proposed = polygon_only(proposed.intersection(domain))
                if not forbidden.isEmpty():
                    proposed = polygon_only(proposed.difference(forbidden))
            else:
                proposed = polygon_only(proposed.intersection(domain))
            if clip is not None:
                proposed = polygon_only(clip(proposed))
            if proposed.isEmpty() or not proposed.isGeosValid():
                continue
            # A final independent cut on the actual output catches lines
            # whose tips were inside the padded envelope, but cross output.
            parts, fc, fr, _ = finish_cut(
                proposed, body, support, lines, res, anchors=anchors
            )
            if not parts or any(not p.isGeosValid() for p in parts):
                continue
            if not forbidden.isEmpty() and any(
                p.intersection(forbidden).area() > eps for p in parts
            ):
                continue
            if anchors and any(
                not any(f.intersects(p) for f in parts) for p in anchors
            ):
                continue
            if anchors and any(
                not any(f.intersects(p) for p in anchors) for f in parts
            ):
                continue
            return (
                parts,
                factor,
                max(cuts, dc, pc, fc),
                max(removed, dr, pr, fr),
            )
        except ValueError:
            continue
    raise ValueError(
        text(
            'Could not finish this block while retaining the selection and '
            'respecting the cut. Reduce the cell size for subpixel corners.'
        )
    )


def close_neighbor_gaps(candidate, body, occupied, res, extra, polygon_only):
    """Recover small gaps beside existing polygons BEFORE cutting.

    The occupied geometry is immutable. At zero extra reach only compensate
    raster/smoothing retreat (one working cell). Positive reach is explicit.
    Closing a local union rounds the temporary bridge; adding only the new
    part near both polygons avoids changing free contacts elsewhere.
    The caller MUST subtract occupied and apply the exact network afterwards.
    """
    if candidate.isEmpty() or occupied.isEmpty():
        return candidate
    reach = max(float(res), float(extra))
    if candidate.distance(occupied) > reach:
        return candidate
    near = polygon_only(occupied.intersection(candidate.buffer(reach * 3, 12)))
    if near.isEmpty():
        return candidate
    joint = polygon_only(QgsGeometry.unaryUnion([candidate, near]))
    radius = reach * 0.7
    closed = polygon_only(joint.buffer(radius, 12).buffer(-radius, 12))
    if closed.isEmpty() or not closed.isGeosValid():
        return candidate
    # Limit extension to where original raster evidence was nearby. The
    # corridor is only for finishing and never authorizes a new seed/face.
    corridor = polygon_only(
        candidate.buffer(reach, 12)
        .intersection(near.buffer(reach, 12))
        .intersection(body.buffer(reach, 12))
    )
    addition = polygon_only(closed.difference(joint).intersection(corridor))
    # Keep original smooth shape, add only closure (no erosion), then cut.
    trial = polygon_only(QgsGeometry.unaryUnion([candidate, addition]))
    return trial if not trial.isEmpty() and trial.isGeosValid() else candidate
