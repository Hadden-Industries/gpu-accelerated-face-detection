"""Native window traversal and cross-pass association in upright coordinates."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import math

from .analysis import ReferenceSettings


@dataclass(frozen=True, slots=True)
class Detection:
    """Trace a proposal to its pass, keeping YuNet's within-pass separation."""

    box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...] | None
    score: float
    source: int
    edge_errors: tuple[float, float, float, float] = (0., 0., 0., 0.)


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
        return all(x == y or abs(x-y) < ex+ey for x, y, ex, ey in
                   zip(a.box, b.box, a.edge_errors, b.edge_errors))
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
    """Measure worst displacement of a box corner or corresponding point."""
    distance = max(math.dist(a.box[:2], b.box[:2]), math.dist(a.box[2:], b.box[2:]))
    if a.landmarks is None or b.landmarks is None:
        return distance
    return max(distance, *(math.dist(p, q) for p, q in zip(a.landmarks, b.landmarks)))


def _nearest(groups, settings, check):
    """Sweep by left edge and retain just the best partner for each group."""
    nearest = {}
    active = []
    for i, group in enumerate(groups):
        check()
        active = [j for j in active if groups[j][0].box[2] > group[0].box[0]]
        for j in active:
            check()
            if not all(_compatible(a, b, settings) for a in group for b in groups[j]):
                continue
            distance = max(_distance(a, b) for a in group for b in groups[j])
            for index, partner in ((i, j), (j, i)):
                if index not in nearest or (distance, partner) < nearest[index]:
                    nearest[index] = (distance, partner)
        active.append(i)
    return nearest


def associate(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[Detection]:
    """Sweep by left edge. Only compare groups still overlapping in x.

    Retain proposal records, never tile images or a pairwise matrix.
    Reject chains through one ambiguous detection by requiring agreement
    with every member. The cancellation callback may raise at any step.
    """
    if not settings.tiles:
        yield from proposals
        return
    groups = [[face] for face in sorted(proposals, key=lambda item: item.box)]
    # Commit only mutual nearest matches. A later proposal can therefore
    # claim its exact counterpart before a nearby face consumes it.
    while nearest := _nearest(groups, settings, check):
        for i, (_, j) in nearest.items():
            if i < j and nearest[j][1] == i:
                groups[i].extend(groups[j])
                groups[j].clear()
        groups = [group for group in groups if group]
    for group in groups:
        check()
        yield _merge(group, settings.weighted)
