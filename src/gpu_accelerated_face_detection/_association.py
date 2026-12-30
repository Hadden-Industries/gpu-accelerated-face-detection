"""Native window traversal and cross-pass association in upright coordinates."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
import math

from scipy.sparse import csr_array
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .analysis import ReferenceSettings


@dataclass(frozen=True, slots=True)
class Detection:
    """Trace a proposal to its pass, keeping YuNet's within-pass separation."""

    box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...] | None
    score: float
    source: int
    # Detector x, y, width and height as (tile offset, lower, upper).
    intervals: tuple[tuple[int, float, float], ...] = ()


def origins(length: int) -> Iterator[int]:
    """Shift the last native window flush with the border exactly once."""
    last = max(0, length - 1280)
    yield from range(0, last, 1024)
    yield last


def _compatible(a: Detection, b: Detection, settings: ReferenceSettings) -> bool:
    """Require matching geometry across different views, never identity scores."""
    if a.source == b.source:
        return False
    if a.landmarks is None or b.landmarks is None:
        # Without keypoints, only coincident boxes identify the same region.
        # Adjacent FP32 values at the same scale touch at a rounding
        # midpoint. Require overlapping interiors, not just that boundary.
        if not a.intervals or not b.intervals:
            return False
        return all(
            math.fsum((dx-dy, lo, -other_hi)) < 0
            and math.fsum((dy-dx, other_lo, -hi)) < 0
            for (dx, lo, hi), (dy, other_lo, other_hi) in zip(a.intervals, b.intervals)
        )
    x, y, r, d = a.box
    u, v, s, t = b.box
    area = max(0., min(r, s)-max(x, u)) * max(0., min(d, t)-max(y, v))
    union = (r-x)*(d-y) + (s-u)*(t-v) - area
    if area < settings.minimum_iou * union:
        return False
    limit = settings.point_tolerance * min(r-x, d-y, s-u, t-v)
    return all(math.dist(p, q) <= limit for p, q in zip(a.landmarks, b.landmarks))


def _merge(group: list[Detection], weighted: bool) -> Detection:
    """Prefer usable geometry. Fuse only complete, corresponding points."""
    usable = [face for face in group if face.landmarks is not None]
    best = max(usable or group, key=lambda face: face.score)
    if not weighted or len(usable) < 2 or not best.score:
        return best
    total = math.fsum(face.score for face in usable)

    def average(values):
        return math.fsum(face.score * v for face, v in zip(usable, values)) / total

    box = tuple(map(average, zip(*(face.box for face in usable))))
    points = tuple(tuple(map(average, zip(*column)))
                   for column in zip(*(face.landmarks for face in usable)))
    return Detection(box, points, best.score, best.source)


def _distance(a: Detection, b: Detection) -> float:
    """Charge both corner motion and corresponding landmark motion in pixels."""
    corners = math.dist(a.box[:2], b.box[:2]) + math.dist(a.box[2:], b.box[2:])
    if a.landmarks is None or b.landmarks is None:
        return corners
    return corners + math.fsum(math.dist(p, q) for p, q in zip(a.landmarks, b.landmarks))


def _prior_matches(faces, settings, check):
    """Sweep once, indexing compatible edges by the later pass's proposal."""
    matches = [{} for _ in faces]
    active = []
    for index in sorted(range(len(faces)), key=lambda i: faces[i].box[0]):
        check()
        left, top, _, bottom = faces[index].box
        active = [i for i in active if faces[i].box[2] > left]
        for other in active:
            check()
            if faces[other].box[3] <= top or bottom <= faces[other].box[1]:
                continue
            if _compatible(faces[index], faces[other], settings):
                earlier, later = sorted((index, other))
                matches[later][earlier] = _distance(faces[index], faces[other])
        active.append(index)
    return matches


def _assign_pass(indices, groups, matches, check):
    """Maximise one-to-one matches, then minimise total mean group displacement."""
    rows, columns, costs = [], [], []
    # Only anchors of compatible groups need columns. Every other member
    # must also match, so a chain through an ambiguous face cannot join them.
    anchors = {}
    for row, index in enumerate(indices):
        check()
        neighbours = matches[index]
        for anchor in sorted(neighbours):
            check()
            group = groups.get(anchor)
            if group is None or not all(member in neighbours for member in group):
                continue
            rows.append(row)
            columns.append(anchors.setdefault(anchor, len(anchors)))
            costs.append(math.fsum(neighbours[member] for member in group) / len(group))
    if not costs:
        return {}
    # A common scale preserves relative costs. Real edges cost 1..2 (sparse
    # zero means absent). A private unmatched column costs more than every
    # row's real edge combined, so one extra match beats any distance saving.
    count = len(indices)
    scale = max(costs) or 1.
    weights = [1. + cost / scale for cost in costs] + [2.*count + 1.] * count
    rows.extend(range(count))
    columns.extend(range(len(anchors), len(anchors)+count))
    graph = csr_array((weights, (rows, columns)), shape=(count, len(anchors)+count))
    check()
    assigned_rows, assigned_columns = min_weight_full_bipartite_matching(graph)
    check()
    targets = list(anchors)
    return {indices[row]: targets[column] for row, column in zip(assigned_rows, assigned_columns)
            if column < len(targets)}


def associate(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[Detection]:
    """Assign each pass jointly against groups from preceding passes.

    Canonical order resolves ties independently of detector row order. Keep
    proposals and sparse compatibility edges, never images or a dense matrix.
    """
    if not settings.tiles:
        yield from proposals
        return
    faces = sorted(proposals, key=lambda face: (
        face.source, face.box, face.landmarks or (), -face.score, face.intervals,
    ))
    matches = _prior_matches(faces, settings, check)
    groups = {}
    for _, batch in groupby(range(len(faces)), key=lambda index: faces[index].source):
        indices = list(batch)
        assignment = _assign_pass(indices, groups, matches, check)
        for index in indices:
            check()
            groups.setdefault(assignment.get(index, index), []).append(index)
            matches[index].clear()
    for group in groups.values():
        check()
        yield _merge([faces[index] for index in group], settings.weighted)
