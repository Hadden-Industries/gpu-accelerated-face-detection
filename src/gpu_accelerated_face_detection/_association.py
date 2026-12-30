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
        return a.box == b.box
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
    active = []
    for face in sorted(proposals, key=lambda item: item.box[0]):
        check()
        remaining = []
        matched = False
        for group in active:
            check()
            if group[0].box[2] <= face.box[0]:
                yield _merge(group, settings.weighted)
                continue
            remaining.append(group)
            if not matched and all(_compatible(other, face, settings) for other in group):
                group.append(face)
                matched = True
        if not matched:
            remaining.append([face])
        active = remaining
    for group in active:
        check()
        yield _merge(group, settings.weighted)
