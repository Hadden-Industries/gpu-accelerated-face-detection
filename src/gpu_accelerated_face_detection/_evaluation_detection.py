"""Independent, per-original one-to-one detection checks for labelled pilots."""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from ._profile import _identifier

type Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True, repr=False)
class Face:
    """Independent label in upright xyxy pixels. None marks disputed identity."""

    id: str
    box: Box
    person: str | None
    size: Literal["small", "portrait", "other"] = "other"


@dataclass(frozen=True, slots=True, repr=False)
class Photo:
    """One canonical original, including negatives. Use unique families for singletons."""

    id: str
    event: str
    family: str
    faces: tuple[Face, ...]


@dataclass(frozen=True, slots=True, repr=False)
class Detection:
    """One raw predicted box and its confidence before the operating cutoff."""

    box: Box
    score: float


@dataclass(frozen=True, slots=True, repr=False)
class ImageResult:
    """Explicit outcome per original. None means decoding failed."""

    photo: str
    detections: tuple[Detection, ...] | None


@dataclass(frozen=True, slots=True)
class Recall:
    """Raw support accompanies every rate. No eligible labels yields None."""

    tp: int
    misses: int

    @property
    def recall(self) -> Fraction | None:
        return rate(self.tp, self.tp + self.misses)


@dataclass(frozen=True, slots=True)
class Counts(Recall):
    """False positives include repeated predictions and hits on negatives."""

    fp: int
    photos: int
    small: Recall
    portrait: Recall
    matched: frozenset[str] = field(repr=False)

    @property
    def fp_per_photo(self) -> Fraction:
        return Fraction(self.fp, self.photos)


@dataclass(frozen=True, slots=True)
class DetectionReport:
    """Independent inclusive IoU .50 and .75 results, with decode and identity gaps."""

    primary: Counts
    strict: Counts
    failed: int
    disputed: int


def require(condition: bool) -> None:
    """Never interpolate private inputs into diagnostics."""
    if not condition:
        raise ValueError("Invalid or incomplete evaluation evidence")


def rate(numerator: int, denominator: int) -> Fraction | None:
    return Fraction(numerator, denominator) if denominator else None


def identifier(value: str) -> str:
    require(_identifier(value))
    return value


def rows[T](values: tuple[T, ...], cls: type[T]) -> tuple[T, ...]:
    require(type(values) is tuple and all(type(v) is cls for v in values))
    return values


def unique(values: tuple[str, ...]) -> set[str]:
    result = {identifier(value) for value in rows(values, str)}
    require(len(result) == len(values))
    return result


def number(value: float) -> float:
    require(type(value) in (float, int) and -float("inf") < value < float("inf"))
    return value


def _rectangle(box: Box) -> tuple[Fraction, ...]:
    require(type(box) is tuple and len(box) == 4)
    l, t, r, b = (Fraction(number(v)) for v in box)
    require(0 <= l < r and 0 <= t < b)
    return l, t, r, b, (r - l) * (b - t)


def labels(photos: tuple[Photo, ...]) -> dict[str, tuple[Photo, Face]]:
    """Validate identities once across all originals, even failed images."""
    require(bool(rows(photos, Photo)))
    unique(tuple(p.id for p in photos))
    index = {}
    for photo in photos:
        identifier(photo.event)
        identifier(photo.family)
        for face in rows(photo.faces, Face):
            require(identifier(face.id) not in index)
            _rectangle(face.box)
            require(type(face.size) is str and face.size in ("small", "portrait", "other"))
            if face.person is not None:
                identifier(face.person)
            index[face.id] = (photo, face)
    return index


def _matched(faces: tuple[Face, ...], boxes: list[Box], threshold: Fraction) -> set[str]:
    """Sparse maximum cardinality per photo. Canonical row/column order breaks ties."""
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if not faces or not boxes:
        return set()
    # One column per geometry. The tally still charges every kept prediction.
    rectangles = [_rectangle(box) for box in sorted(set(boxes))]
    columns, offsets = [], [0]
    ordered = sorted(faces, key=lambda face: face.id)
    for face in ordered:
        l, t, r, b, area = _rectangle(face.box)
        for i, (x, y, u, v, other) in enumerate(rectangles):
            width, height = min(r, u) - max(l, x), min(b, v) - max(t, y)
            overlap = max(0, width) * max(0, height)
            if overlap >= threshold * (area + other - overlap):
                columns.append(i)
        offsets.append(len(columns))
    graph = csr_array(([1] * len(columns), columns, offsets), shape=(len(faces), len(rectangles)))
    assignment = maximum_bipartite_matching(graph, perm_type="column")
    return {f.id for f, column in zip(ordered, assignment, strict=True) if column >= 0}


def detect(photos: tuple[Photo, ...], images: tuple[ImageResult, ...], cutoff: float) -> DetectionReport:
    """Apply one inclusive confidence cutoff at both IoUs. Count every original."""
    truth = labels(photos)
    number(cutoff)
    require(unique(tuple(i.photo for i in rows(images, ImageResult))) == {p.id for p in photos})
    kept = {}
    for image in images:
        boxes = []
        if image.detections is not None:
            for d in rows(image.detections, Detection):
                _rectangle(d.box)
                if number(d.score) >= cutoff:
                    boxes.append(d.box)
        kept[image.photo] = boxes

    def tally(threshold: Fraction) -> Counts:
        matched = set()
        for photo in photos:
            matched.update(_matched(photo.faces, kept[photo.id], threshold))

        def subgroup(size: str) -> Recall:
            ids = {f.id for _, f in truth.values() if f.size == size}
            return Recall(len(ids & matched), len(ids - matched))

        return Counts(len(matched), len(truth) - len(matched),
                      sum(map(len, kept.values())) - len(matched), len(photos),
                      subgroup("small"), subgroup("portrait"), frozenset(matched))

    return DetectionReport(tally(Fraction(1, 2)), tally(Fraction(3, 4)),
                           sum(i.detections is None for i in images),
                           sum(f.person is None for _, f in truth.values()))
