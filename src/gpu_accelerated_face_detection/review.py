"""Local duplicate suggestions, quality cautions and exploratory retrieval views."""

from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil, floor
from sys import maxsize
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ._detection import Detection, _merge, association_groups
from ._profile import _finite
from ._session import _observations, _pixels, _release_tracebacks, _resource_kind, _validate_measurements
from .analysis import AnalyzeRequest, Observation, QualityCues
from .gallery import PhotoHit, RankFailure, Ranking

if TYPE_CHECKING:
    from ._reference import Reference


@dataclass(frozen=True, slots=True, repr=False)
class FrameReview:
    """Keep every original result and its raw pass IDs, even when hidden.

    Suppressed keys map directly to visible representatives in this frame.
    Reasons distinguish automatic containment from fresh context confirmation.
    No decision describes identity or transfers to another analysis.
    """

    observations: Mapping[str, Observation]
    sources: Mapping[str, frozenset[int]]
    visible: Mapping[str, Observation]
    suppressed: Mapping[str, str]
    reasons: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class QualityAssessment:
    """Detached reference measurements and ordered review cautions.

    The short side is in upright pixels. Missing aligned measurements
    produce both cues=None and a missing-cues flag. An empty tuple
    gives no guarantee of reliable recognition or a particular tier.
    """

    short_side: float
    score: float
    cues: QualityCues | None
    flags: tuple[str, ...]


def assess_quality(observation: Observation) -> QualityAssessment:
    """Describe a validated reference observation without consulting embeddings.

    Raise ValueError for malformed measurements. Only the original frame
    validator can check the actual image bounds. These exploratory cutoffs
    assume the unchanged SFace reference crop and do not determine identity.
    """
    # A flat RGB8 buffer cannot exceed the platform index limit.
    try:
        _validate_measurements(observation, maxsize, maxsize)
    except OverflowError:
        raise ValueError from None
    if not 0 <= observation.score <= 1:
        raise ValueError

    side = _short_side(observation)
    flags = []
    if side < 64:
        flags.append("small-face")
    cues = observation.cues
    if cues is None:
        flags.append("missing-cues")
    else:
        cues = replace(cues)
        if cues.eye_distance < 32:
            flags.append("small-eye-distance")
        if abs(cues.roll_degrees) > 15:
            flags.append("high-roll")
        if cues.mean_luma < 50:
            flags.append("dark")
        elif cues.mean_luma > 210:
            flags.append("bright")
        if cues.laplacian_variance < 80:
            flags.append("low-detail")
    if observation.score < .80:
        flags.append("weak-detection")
    return QualityAssessment(side, observation.score, cues, tuple(flags))


@dataclass(frozen=True, slots=True, repr=False)
class RankingReview:
    """Original page and ordered sections sharing its complete photo hits."""

    ranking: Ranking
    first: tuple[PhotoHit, ...]
    possible: tuple[PhotoHit, ...]
    expanded: tuple[PhotoHit, ...]


def band_for_score(score: float) -> Literal["first", "possible", "expanded"]:
    """Choose a review section from an unrounded SFace reference dot product.

    Require a finite float or int representable as a finite float. Raise
    ValueError otherwise. Sections imply neither probability nor identity.
    """
    try:
        if not _finite(score):
            raise ValueError
    except OverflowError:
        raise ValueError from None
    if score >= .50:
        return "first"
    if score >= .40:
        return "possible"
    return "expanded"


def present_ranking(ranking: Ranking | RankFailure) -> RankingReview | RankFailure:
    """Partition one trusted SFace reference page or return its failure unchanged.

    Each photo's best remaining score determines its section. Keep every
    supporting face with that photo. Never backfill from other pages or
    recover faces already excluded by the ranking policy.
    """
    if isinstance(ranking, RankFailure):
        return ranking
    sections: dict[str, list[PhotoHit]] = {"first": [], "possible": [], "expanded": []}
    for hit in ranking.hits:
        sections[band_for_score(hit.score)].append(hit)
    return RankingReview(ranking, tuple(sections["first"]), tuple(sections["possible"]),
                         tuple(sections["expanded"]))


def _passes(reference, image, small_edge):
    """Reserve a distinct source even on frames with very many native tiles."""
    extra = 1_000_000
    for face in reference._detect(image):
        extra = max(extra, face.source+1)
        yield face
    if small_edge is not None and max(image.shape[:2]) > small_edge:
        for face in reference._pass(image, 0, 0, 0, long_edge=small_edge):
            yield replace(face, source=extra)


def _review_detection(face, source: int) -> Detection:
    """Lift published coordinates before any review arithmetic, even midpoint sums."""
    left, top, right, bottom = map(Fraction, face.box)
    points = None if face.landmarks is None else tuple(
        (Fraction(x), Fraction(y)) for x, y in face.landmarks
    )
    return Detection((left, top, right, bottom), points, face.score, source)


def _centre(box) -> tuple[Fraction, Fraction]:
    l, t, r, b = box
    return (l+r)/2, (t+b)/2


def _covers(box, point: tuple[Fraction, Fraction]) -> bool:
    l, t, r, b = box
    x, y = point
    return l <= x < r and t <= y < b


def _short_side(face):
    left, top, right, bottom = face.box
    return min(right-left, bottom-top)


def _distances(first: Detection, second: Detection):
    return sorted((px-qx)**2+(py-qy)**2
                  for (px, py), (qx, qy) in zip(first.landmarks, second.landmarks))


def _consistent(first: Detection, second: Detection):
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


def _relation(first: Detection, second: Detection):
    """Classify coverage of the smaller published half-open box."""
    l, t, r, b = first.box
    x, y, u, v = second.box
    if (l <= x and t <= y and r >= u and b >= v) or (x <= l and y <= t and u >= r and v >= b):
        # Missing points alone cannot contradict complete enclosure.
        if first.landmarks is None or second.landmarks is None or _consistent(first, second):
            return "automatic"
        return "competitor"

    area = max(0, min(r, u)-max(l, x))*max(0, min(b, v)-max(t, y))
    small, large = sorted(((r-l)*(b-t), (u-x)*(v-y)))
    mutual = _covers(first.box, _centre(second.box)) and _covers(second.box, _centre(first.box))
    if not mutual and 2*area < small:
        return "incidental"
    if 10*area >= 7*small and large <= 4*small and _consistent(first, second):
        if 10*area >= 9*small:
            return "automatic"
        if mutual:
            return "contextual"
    return "competitor"


def _isolated_groups(original, sources, check):
    """Require every competing neighbour to agree with every member.

    Give the sweep unique row IDs so it also finds same-pass competitors.
    Count agreeing edges instead of materializing a dense adjacency matrix.
    """
    # Fused anchors can conceal other passes. Only a single real source rules out every pair.
    if not sources or all(ids == sources["0"] and len(ids) == 1 for ids in sources.values()):
        return

    from networkx.utils import UnionFind
    from ._association import _overlapping_pairs

    indexed = []
    for i, face in enumerate(original.values()):
        check()
        indexed.append(_review_detection(face, i))
    regions = {i: face.box for i, face in enumerate(indexed)}
    parts = UnionFind()
    degree = [0]*len(indexed)
    contextual = set()
    for i, j in _overlapping_pairs(indexed, regions, check, required=regions):
        relation = _relation(indexed[i], indexed[j])
        if relation == "incidental":
            continue
        parts.union(i, j)
        if relation in ("automatic", "contextual") and sources[str(i)].isdisjoint(sources[str(j)]):
            degree[i] += 1
            degree[j] += 1
            if relation == "contextual":
                contextual.add(i)  # One endpoint marks the whole connected component.
    for part in parts.to_sets():
        check()
        if all(degree[i] == len(part)-1 for i in part):
            yield {str(i): indexed[i] for i in sorted(part)}, not contextual.isdisjoint(part)


def _confirmed(reference, image, group, exact, small_edge):
    """Select an existing, closely corroborated anchor. Never embed the confirmation."""
    from ._reference import _publish_geometry

    left, top, right, bottom = (op(values) for op, values in zip(
        (min, min, max, max), zip(*(face.box for face in group.values()))))
    # Keep the existing crop window. Only eligibility uses exact geometry.
    union = tuple(map(Fraction, (left, top, right, bottom)))
    centres = [_centre(face.box) for face in exact.values()]
    pad = max(right-left, bottom-top)/2
    x, y = max(0, floor(left-pad)), max(0, floor(top-pad))
    crop = image[y:ceil(bottom+pad), x:ceil(right+pad)]
    # Native tiles always have a 1280-pixel long edge. Only global passes
    # can repeat this window, and only if clipping restored the whole frame.
    # For that same rectangle the effective long edge fixes both rounded axes.
    edge = 480
    if crop.shape == image.shape:
        longest = max(image.shape[:2])
        if any(min(longest, prior) == min(longest, edge)
               for prior in (reference.settings.long_edge, small_edge) if prior is not None):
            return None
    hit = None
    in_union = 0
    for local in reference._pass(crop, 0, 0, 0, long_edge=edge):
        l, t, r, b = local.box
        box = (l+x, t+y, r+x, b+y)
        if not (_covers(union, _centre(box))
                or any(_covers(box, point) for point in centres)):
            continue
        # Consume all rows even after a veto so malformed output still fails.
        in_union += 1
        if in_union > 1 or _publish_geometry(local.box, local.landmarks)[1] is None:
            continue
        # Translate exact coordinates only after checking crop-local eligibility.
        points = tuple((u+x, v+y) for u, v in local.landmarks)
        box, points = _publish_geometry(box, points)
        if points is not None:
            hit = replace(local, box=box, landmarks=points)
    if in_union != 1 or hit is None:
        return None
    candidate = _review_detection(hit, hit.source)
    if not all(_covers(candidate.box, point) for point in centres):
        return None
    if not all(_consistent(candidate, face) for face in exact.values()):
        return None
    anchors = [key for key, face in exact.items() if group[key].vectors
               and 25*_distances(candidate, face)[-1] <= min(_short_side(candidate), _short_side(face))**2]
    if not anchors:
        return None
    if reference._crop(image, hit.box, hit.landmarks, hit.score) is None:
        return None
    return max(anchors, key=lambda key: group[key].score)


def inspect_frame(
    reference: Reference, width: int, height: int, pixels: memoryview, *, small_edge: int | None = None,
) -> FrameReview:
    """Borrow flat upright RGB8 for one synchronous, opt-in local review.

    Supply a trusted, already prepared Reference. Keep pixels stable until
    return. A smaller global pass (e.g. 640) joins the original association
    before keys are assigned. Invalid inputs and malformed results raise
    ValueError, cancellation raises concurrent.futures.CancelledError,
    allocation failures raise MemoryError and other faults raise RuntimeError.
    """
    result = _attempt(reference, width, height, pixels, small_edge)
    del reference, width, height, pixels, small_edge
    if isinstance(result, FrameReview):
        return result
    raise result


def _attempt(
    reference: Reference, width: int, height: int, pixels: memoryview, small_edge: int | None,
) -> FrameReview | type[Exception]:
    """Consume processing frames before the public wrapper raises a fresh signal."""
    try:
        return _inspect(reference, width, height, pixels, small_edge)
    except (Exception, AsyncCancelledError) as error:
        _release_tracebacks(error)
        if isinstance(error, (CancelledError, AsyncCancelledError)):
            return CancelledError
        if _resource_kind(error) == "memory":
            return MemoryError
        if isinstance(error, ValueError):
            return ValueError
        return RuntimeError


def _inspect(
    reference: Reference, width: int, height: int, pixels: memoryview, small_edge: int | None,
) -> FrameReview:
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
    reasons = {}
    for exact, contextual in _isolated_groups(original, sources, reference.check):
        group = {key: original[key] for key in exact}
        anchors = [key for key, face in group.items() if face.vectors]
        if not anchors:
            continue
        if contextual:
            best = _confirmed(reference, image, group, exact, small_edge)
            reason = "cross-view-containment-confirmed"
        else:
            # Sorted original indices break score ties in both paths.
            best = max(anchors, key=lambda key: group[key].score)
            reason = "cross-view-containment-automatic"
        if best is not None:
            for key in group:
                if key != best:
                    suppressed[key] = best
                    reasons[key] = reason
    visible = {key: face for key, face in original.items() if key not in suppressed}
    reference.check()
    return FrameReview(original, MappingProxyType(sources), MappingProxyType(visible),
                       MappingProxyType(suppressed), MappingProxyType(reasons))
