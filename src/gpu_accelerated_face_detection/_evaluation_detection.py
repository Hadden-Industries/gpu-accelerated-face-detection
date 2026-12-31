"""Independent, per-original one-to-one detection checks for labelled pilots."""

from dataclasses import dataclass, field
from fractions import Fraction
from heapq import nsmallest
from math import lcm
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
    """Keep false positives for every original, including duplicates and hits on negatives."""

    fp: int
    photos: int
    small: Recall
    portrait: Recall
    matched: frozenset[str] = field(repr=False)
    fp_by_photo: frozenset[tuple[str, int]] = field(repr=False)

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


def _matched(faces: tuple[Face, ...], boxes: list[Box], threshold: Fraction) -> dict[str, Box]:
    """Maximize count, then total IoU, then prefer earlier face IDs and boxes."""
    import networkx as nx

    if not faces or not boxes:
        return {}
    # Integer geometry nodes are distinct from string IDs. Charge duplicates in tally.
    distinct = sorted(set(boxes))
    rectangles = [_rectangle(box) for box in distinct]
    graph = nx.Graph(backend="networkx")
    for face in faces:
        l, t, r, b, area = _rectangle(face.box)
        for i, (x, y, u, v, other) in enumerate(rectangles):
            width, height = min(r, u) - max(l, x), min(b, v) - max(t, y)
            overlap = max(0, width) * max(0, height)
            union = area + other - overlap
            if overlap >= threshold * union:
                graph.add_edge(face.id, i, iou=overlap / union)

    matched = {}
    for nodes in nx.connected_components(graph, backend="networkx"):
        # Independent components keep the exact common denominator local.
        ids = sorted(node for node in nodes if isinstance(node, str))
        columns = sorted(node for node in nodes if isinstance(node, int))
        if len(ids) == 1:
            face = ids[0]
            best = min(columns, key=lambda i: (-graph[face][i]["iou"], i))
            matched[face] = distinct[best]
            continue
        if len(columns) == 1:
            column = columns[0]
            best = min(ids, key=lambda f: (-graph[f][column]["iou"], f))
            matched[best] = distinct[column]
            continue

        # With k vertices on the smaller side, at most k-1 better neighbours
        # can be occupied. Replacing a lower choice improves IoU or the tie-break.
        # Bound the denominator inputs and tie digits before integer scaling.
        smaller = ids if len(ids) <= len(columns) else columns
        edges = []
        for node in smaller:
            neighbours = graph[node]
            choices = nsmallest(len(smaller), neighbours, key=lambda n: (-neighbours[n]["iou"], n))
            edges.extend((node, choice) for choice in choices)
        component = graph.edge_subgraph(edges)
        ids = [node for node in ids if node in component]
        columns = [node for node in columns if node in component]
        scale = lcm(*(iou.denominator for _, _, iou in component.edges(data="iou")))
        # One digit per ID encodes its selected box (zero for unmatched).
        # Even the largest combined tie-break is less than one scaled IoU unit.
        radix = len(columns) + 1
        digits = {column: radix - 1 - index for index, column in enumerate(columns)}
        unit = radix ** len(ids)
        place = unit
        for face_id in ids:
            place //= radix
            for column, edge in component[face_id].items():
                iou = edge["iou"]
                exact = iou.numerator * (scale // iou.denominator)
                edge["weight"] = exact * unit + digits[column] * place
        pairs = nx.max_weight_matching(component, maxcardinality=True, backend="networkx")
        for a, b in pairs:
            face_id, column = (a, b) if isinstance(a, str) else (b, a)
            matched[face_id] = distinct[column]
    return matched


def detect(photos: tuple[Photo, ...], images: tuple[ImageResult, ...], cutoff: float) -> DetectionReport:
    """Apply one inclusive confidence cutoff at both IoUs. Count every original."""
    return detect_with_unmatched(photos, images, cutoff)[0]


def detect_with_unmatched(photos: tuple[Photo, ...], images: tuple[ImageResult, ...],
                          cutoff: float) -> tuple[DetectionReport, dict[str, set[Box]]]:
    """Keep distinct unmatched primary geometries for index checks outside the report."""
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

    unmatched = {}

    def tally(threshold: Fraction) -> Counts:
        matched = set()
        fp_by_photo = {}
        for photo in photos:
            boxes = kept[photo.id]
            hits = _matched(photo.faces, boxes, threshold)
            matched.update(hits)
            fp_by_photo[photo.id] = len(boxes) - len(hits)
            if threshold == Fraction(1, 2):
                unmatched[photo.id] = set(boxes).difference(hits.values())

        def subgroup(size: str) -> Recall:
            ids = {f.id for _, f in truth.values() if f.size == size}
            return Recall(len(ids & matched), len(ids - matched))

        return Counts(len(matched), len(truth) - len(matched),
                      sum(fp_by_photo.values()), len(photos),
                      subgroup("small"), subgroup("portrait"), frozenset(matched),
                      frozenset(fp_by_photo.items()))

    return DetectionReport(tally(Fraction(1, 2)), tally(Fraction(3, 4)),
                           sum(i.detections is None for i in images),
                           sum(f.person is None for _, f in truth.values())), unmatched
