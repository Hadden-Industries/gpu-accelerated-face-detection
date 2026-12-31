"""Reversible frame-local duplicate suggestions for a prepared reference adapter."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil, floor
from types import MappingProxyType
from typing import TYPE_CHECKING

from ._detection import _merge, association_groups
from ._session import _observations, _pixels
from .analysis import AnalyzeRequest, Observation

if TYPE_CHECKING:
    from ._reference import Reference


@dataclass(frozen=True, slots=True, repr=False)
class FrameReview:
    """Keep every original result and its raw pass IDs, even when hidden.

    Suppressed keys map directly to visible representatives in this frame.
    No decision describes identity or transfers to another analysis.
    """

    observations: Mapping[str, Observation]
    sources: Mapping[str, frozenset[int]]
    visible: Mapping[str, Observation]
    suppressed: Mapping[str, str]
    reasons: Mapping[str, str]


def _passes(reference, image, small_edge):
    """Reserve a distinct source even on frames with very many native tiles."""
    extra = 1_000_000
    for face in reference._detect(image):
        extra = max(extra, face.source+1)
        yield face
    if small_edge is not None and max(image.shape[:2]) > small_edge:
        for face in reference._pass(image, 0, 0, 0, long_edge=small_edge):
            yield replace(face, source=extra)


def _centre(box):
    l, t, r, b = box
    return (l+r)/2, (t+b)/2


def _covers(box, point):
    l, t, r, b = box
    x, y = point
    return l <= x < r and t <= y < b


def _short_side(face):
    left, top, right, bottom = face.box
    return min(right-left, bottom-top)


def _distances(first, second):
    return sorted((px-qx)**2+(py-qy)**2
                  for (px, py), (qx, qy) in zip(first.landmarks, second.landmarks))


def _consistent(first, second):
    """Allow localized drift but veto displaced faces or incompatible eye lines."""
    side = max(_short_side(first), _short_side(second))
    if first.landmarks is None or second.landmarks is None:
        dx, dy = (p-q for p, q in zip(_centre(first.box), _centre(second.box)))
        return first.landmarks != second.landmarks and 16*(dx*dx+dy*dy) <= side*side
    distances = _distances(first, second)
    if 16*distances[2] > side*side or 4*distances[-1] > side*side:
        return False
    (x, y), (u, v) = first.landmarks[:2]
    (a, b), (c, d) = second.landmarks[:2]
    # Midpoints within a quarter side, and eye axes within 45 degrees.
    dx, dy = x+u-a-c, y+v-b-d
    dot = (u-x)*(c-a)+(v-y)*(d-b)
    cross = (u-x)*(d-b)-(v-y)*(c-a)
    return 4*(dx*dx+dy*dy) <= side*side and dot > 0 and abs(cross) <= dot


def _relation(first, second):
    """Ignore incidental overlap. Competitors must agree to be hidden together."""
    l, t, r, b = first.box
    x, y, u, v = second.box
    area = max(0, min(r, u)-max(l, x))*max(0, min(b, v)-max(t, y))
    a, d = (r-l)*(b-t), (u-x)*(v-y)
    mutual = _covers(first.box, _centre(second.box)) and _covers(second.box, _centre(first.box))
    if not mutual and 2*area < min(a, d):
        return "incidental"
    if mutual and 5*area >= 4*min(a, d) and max(a, d) <= 4*min(a, d) and _consistent(first, second):
        return "candidate"
    return "competitor"


def _isolated_groups(faces, sources, check):
    """Require every competing neighbour to agree with every member.

    Give the sweep unique row IDs so it also finds same-pass competitors.
    Count agreeing edges instead of materializing a dense adjacency matrix.
    """
    from networkx.utils import UnionFind
    from ._association import _overlapping_pairs

    regions = {i: face.box for i, face in enumerate(faces)}
    indexed = [replace(face, source=i) for i, face in enumerate(faces)]
    parts = UnionFind()
    degree = [0]*len(faces)
    for i, j in _overlapping_pairs(indexed, regions, check, required=regions):
        relation = _relation(faces[i], faces[j])
        if relation == "incidental":
            continue
        parts.union(i, j)
        if relation == "candidate" and sources[str(i)].isdisjoint(sources[str(j)]):
            degree[i] += 1
            degree[j] += 1
    for part in parts.to_sets():
        check()
        if all(degree[i] == len(part)-1 for i in part):
            yield sorted(part)


def _confirmed(reference, image, group, original):
    """Select an existing, closely corroborated anchor. Never embed the confirmation."""
    from ._reference import _publish_geometry

    left, top, right, bottom = (op(values) for op, values in zip(
        (min, min, max, max), zip(*(face.box for face in group.values()))))
    centres = [_centre(face.box) for face in group.values()]
    pad = max(right-left, bottom-top)/2
    x, y = max(0, floor(left-pad)), max(0, floor(top-pad))
    crop = image[y:ceil(bottom+pad), x:ceil(right+pad)]
    hit = None
    in_union = 0
    for local in reference._pass(crop, 0, 0, 0, long_edge=480):
        l, t, r, b = local.box
        box = (l+x, t+y, r+x, b+y)
        if not (_covers((left, top, right, bottom), _centre(box))
                or any(_covers(box, point) for point in centres)):
            continue
        # Consume all rows even after a veto so malformed output still fails.
        in_union += 1
        if in_union > 1 or local.landmarks is None:
            continue
        points = tuple((u+x, v+y) for u, v in local.landmarks)
        hit = replace(local, box=box, landmarks=points)
    if in_union != 1 or hit is None or not all(_covers(hit.box, point) for point in centres):
        return None
    if not all(_consistent(hit, face) for face in group.values()):
        return None
    anchors = [key for key, face in group.items() if original[key].vectors
               and 25*_distances(hit, face)[-1] <= min(_short_side(hit), _short_side(face))**2]
    if not anchors:
        return None
    box, points = _publish_geometry(hit.box, hit.landmarks)
    if points is None or reference._crop(image, box, points, hit.score) is None:
        return None
    return max(anchors, key=lambda key: original[key].score)


def inspect_frame(
    reference: Reference, width: int, height: int, pixels: memoryview, *, small_edge: int | None = None,
) -> FrameReview:
    """Borrow flat upright RGB8 for one synchronous, opt-in local review.

    Supply a trusted, already prepared Reference. Keep pixels stable until
    return. A smaller global pass (e.g. 640) joins the original association
    before keys are assigned. Invalid inputs, cancellation and faults raise.
    """
    if small_edge is not None and (
        type(small_edge) is not int or not 0 < small_edge < reference.settings.long_edge
    ):
        raise ValueError
    request = AnalyzeRequest(token="review", photo="local", profile=reference.profile.profile,
                             width=width, height=height, rgb=pixels)
    view = _pixels(request)
    if view is None:
        raise ValueError
    with view:
        image = reference.frame(width, height, view)
    settings = reference.settings
    groups = association_groups(_passes(reference, image, small_edge), settings, reference.check)
    faces = []
    sources = {}
    for group in groups:
        sources[str(len(faces))] = frozenset(face.source for face in group)
        faces.append(_merge(group, settings.weighted))
    rows = tuple((str(i), reference._observe(image, face)) for i, face in enumerate(faces))
    dimensions = {reference.space.id: reference.space.dimension}
    original = _observations(rows, (), width, height, dimensions, reference.check)
    suppressed = {}
    for indices in _isolated_groups(faces, sources, reference.check):
        group = {str(i): faces[i] for i in indices}
        if any(original[key].vectors for key in group):
            best = _confirmed(reference, image, group, original)
            if best is not None:
                suppressed.update((key, best) for key in group if key != best)
    visible = {key: face for key, face in original.items() if key not in suppressed}
    reasons = {key: "cross-view-containment-confirmed" for key in suppressed}
    reference.check()
    return FrameReview(original, MappingProxyType(sources), MappingProxyType(visible),
                       MappingProxyType(suppressed), MappingProxyType(reasons))
