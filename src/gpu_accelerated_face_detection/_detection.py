"""Projected detections and native pass traversal for the reference adapter."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from .analysis import ReferenceSettings


@dataclass(frozen=True, slots=True)
class Detection:
    """Keep projected proposals exact through association and weighted fusion."""

    box: tuple[Fraction, Fraction, Fraction, Fraction]
    landmarks: tuple[tuple[Fraction, Fraction], ...] | None
    score: float
    source: int
    # Upright rounding intervals for detector x, y, width and height.
    intervals: tuple[tuple[Fraction, Fraction], ...] = ()


def origins(length: int) -> Iterator[int]:
    """Shift the last native window flush with the border exactly once."""
    last = max(0, length - 1280)
    yield from range(0, last, 1024)
    yield last


def _merge(group: list[Detection], weighted: bool) -> Detection:
    """Prefer usable geometry. Fuse only complete, corresponding points."""
    usable = [face for face in group if face.landmarks is not None]
    best = max(usable or group, key=lambda face: face.score)
    if not weighted or len(usable) < 2 or not best.score:
        return best
    weights = [Fraction(face.score) for face in usable]
    total = sum(weights)

    def average(values):
        return sum(weight * v for weight, v in zip(weights, values)) / total

    box = tuple(map(average, zip(*(face.box for face in usable))))
    points = tuple(tuple(map(average, zip(*column)))
                   for column in zip(*(face.landmarks for face in usable)))
    return Detection(box, points, best.score, best.source)


def associate(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[Detection]:
    """Resolve ties independently of detector row order and fuse in the caller."""
    for group in association_groups(proposals, settings, check):
        yield _merge(group, settings.weighted)


def association_groups(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[list[Detection]]:
    """Keep pass membership available to local review before fusion discards it."""
    if not settings.tiles:
        for face in proposals:
            yield [face]
        return
    faces = sorted(proposals, key=lambda face: (
        face.source, face.box, face.landmarks or (), -face.score, face.intervals,
    ))
    # Source is the primary sort key. A single pass cannot have any edges.
    if not faces or faces[0].source == faces[-1].source:
        for face in faces:
            check()
            yield [face]
        return
    # Only proposals from distinct passes can need the optional solvers.
    from ._association import _groups

    groups = _groups(faces, settings, check)
    for anchor in sorted(groups):
        check()
        yield [faces[index] for index in groups[anchor]]
