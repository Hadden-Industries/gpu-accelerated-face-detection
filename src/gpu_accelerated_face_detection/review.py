"""Local duplicate suggestions, quality cautions and exploratory retrieval views."""

from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import zip_longest
from sys import maxsize
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ._detection import _merge, association_groups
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
    Reasons describe overlap with the original group leader, which may
    differ from the visible representative when that leader has no vector.
    No decision describes identity or transfers to another analysis.
    """

    observations: Mapping[str, Observation]
    sources: Mapping[str, frozenset[int]]
    visible: Mapping[str, Observation]
    suppressed: Mapping[str, str]
    reasons: Mapping[str, str]

    def keep_separate(self, first: str, second: str) -> "FrameReview":
        """Reveal a shared group in full, preserving all other display decisions.

        Raise ValueError unless given two distinct original keys from this frame.
        """
        if (type(first) is not str or type(second) is not str or first == second
                or first not in self.observations or second not in self.observations):
            raise ValueError
        representative = self.suppressed.get(first, first)
        if representative != self.suppressed.get(second, second):
            return replace(self)
        remaining = {key: value for key, value in self.suppressed.items() if value != representative}
        return _display(self.observations, self.sources, remaining)


def _display(original, sources, suppressed):
    """Build read-only views from direct links, keeping original order and evidence."""
    visible = {key: face for key, face in original.items() if key not in suppressed}
    reasons = dict.fromkeys(suppressed, "greedy-overlap-over-70-percent-of-smaller-box")
    return FrameReview(original, sources, MappingProxyType(visible),
                       MappingProxyType(suppressed), MappingProxyType(reasons))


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


def _short_side(face):
    left, top, right, bottom = face.box
    return min(right-left, bottom-top)


def _over_threshold(first, second):
    """Compare exact published edges, including any residue lost by float subtraction."""
    l, t, r, b = first
    x, y, u, v = second
    width, height = min(r, u)-max(l, x), min(b, v)-max(t, y)
    return width > 0 and height > 0 and 10*width*height > 7*min((r-l)*(b-t), (u-x)*(v-y))


def _candidates(index, box, horizontal, vertical, check):
    """Use the shorter axis query so disjoint strips in either direction stay cheap."""
    left, top, right, bottom = box
    xs = horizontal.overlapping(left, right, index)
    ys = vertical.overlapping(top, bottom, index)
    by_x, by_y = [], []
    for x, y in zip_longest(xs, ys):
        check()
        if x is None:
            return by_x
        if y is None:
            return by_y
        by_x.append(x)
        by_y.append(y)
    return by_x


def _suppressed(original, check):
    """Claim unassigned originals once, before selecting each usable representative."""
    if len(original) < 2:
        return {}
    from ._association import _ActiveIntervals

    boxes = {}
    for key, face in original.items():
        check()
        boxes[int(key)] = tuple(map(Fraction, face.box))
    # Index both axes by row, independent of the original pass or tile.
    vertical = _ActiveIntervals(boxes)
    horizontal = _ActiveIntervals({i: (t, l, b, r) for i, (l, t, r, b) in boxes.items()})
    for i, (_, _, right, bottom) in boxes.items():
        check()
        horizontal.update(i, (right, i))
        vertical.update(i, (bottom, i))

    def priority(i):
        return original[str(i)].score, i

    claimed = set()
    suppressed = {}
    for leader in sorted(boxes, key=priority, reverse=True):
        check()
        if leader in claimed:
            continue
        group = [leader]
        for peer in _candidates(leader, boxes[leader], horizontal, vertical, check):
            check()
            if _over_threshold(boxes[leader], boxes[peer]):
                group.append(peer)
        usable = (i for i in group if original[str(i)].vectors)
        representative = max(usable, key=priority, default=leader)
        for i in group:
            check()
            claimed.add(i)
            horizontal.update(i)
            vertical.update(i)
            if i != representative:
                suppressed[str(i)] = str(representative)
    return suppressed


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
    result = _display(original, MappingProxyType(sources), _suppressed(original, reference.check))
    reference.check()
    return result
