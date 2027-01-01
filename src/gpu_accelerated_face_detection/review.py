"""Local duplicate suggestions, quality cautions and exploratory retrieval views."""

from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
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


_DEFAULT_OVERLAP_PERCENT: Literal[60, 70] = 60
_MESH_SHA256 = "1055cb9d4a9ca8b8c688902a3a5194311138ba256bcc94e336d8373a5f30c814"
_BLAZE_SHA256 = "bbff11cebd1eb27a1e004cae0b0e63ec8c551cbf34a4451148b4908b8db3eca8"
_FULL_RANGE_SHA256 = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationModels:
    """MediaPipe landmark, short-range and optional full-range TFLite bytes."""

    mesh: bytes = field(repr=False)
    blaze: bytes = field(repr=False)
    full_range: bytes | None = field(default=None, repr=False)

    def _verified_bytes(self) -> tuple[bytes, bytes, bytes | None]:
        """Check all supplied assets before importing the optional provider."""
        mesh, blaze, full = self.mesh, self.blaze, self.full_range
        if (type(mesh) is not bytes or len(mesh) != 1242398 or sha256(mesh).hexdigest() != _MESH_SHA256
                or type(blaze) is not bytes or len(blaze) != 229714 or sha256(blaze).hexdigest() != _BLAZE_SHA256):
            raise ValueError
        if full is not None and (type(full) is not bytes or len(full) != 1083786
                                 or sha256(full).hexdigest() != _FULL_RANGE_SHA256):
            raise ValueError
        return mesh, blaze, full


@dataclass(frozen=True, slots=True, repr=False)
class FrameReview:
    """Keep every original result and its raw pass IDs, even when hidden.

    Validation is empty unless requested. Rejected keys remain in observations
    and sources but never enter recognition, suppression or the visible view.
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
    validation: Mapping[str, Literal["retained", "inconclusive", "rejected"]] = field(
        default_factory=lambda: MappingProxyType({}))
    overlap_percent: Literal[60, 70] = _DEFAULT_OVERLAP_PERCENT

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
        return _display(self.observations, self.sources, remaining, self.validation, self.overlap_percent)


def _display(original, sources, suppressed, validation, overlap_percent):
    """Build read-only views from direct links, keeping original order and evidence."""
    visible = {key: face for key, face in original.items()
               if key not in suppressed and validation.get(key) != "rejected"}
    reasons = dict.fromkeys(suppressed, f"greedy-overlap-over-{overlap_percent}-percent-of-smaller-box")
    return FrameReview(original, sources, MappingProxyType(visible),
                       MappingProxyType(suppressed), MappingProxyType(reasons), validation, overlap_percent)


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


def _over_threshold(first, second, overlap_percent):
    """Compare exact published edges, including any residue lost by float subtraction."""
    l, t, r, b = first
    x, y, u, v = second
    width, height = min(r, u)-max(l, x), min(b, v)-max(t, y)
    return width > 0 and height > 0 and 100*width*height > overlap_percent*min((r-l)*(b-t), (u-x)*(v-y))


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


def _suppressed(original, check, overlap_percent):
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
            if _over_threshold(boxes[leader], boxes[peer], overlap_percent):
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
    validation: ValidationModels | None = None, overlap_percent: Literal[60, 70] = _DEFAULT_OVERLAP_PERCENT,
) -> FrameReview:
    """Borrow flat upright RGB8 for one synchronous, opt-in local review.

    Supply a trusted, already prepared Reference. Keep pixels stable until
    return. A smaller global pass (e.g. 640) joins the original association
    before keys are assigned. Optional validation checks all supplied models
    before inference and classifies every associated box on CPU before
    recognition starts for any face in the frame.
    A leader can claim another box only above overlap_percent of the
    smaller area. Supply the integer 60 (default) or 70 for the previous cutoff.
    Invalid inputs and malformed results raise
    ValueError, cancellation raises concurrent.futures.CancelledError,
    allocation failures raise MemoryError and other faults raise RuntimeError.
    """
    result = _attempt(reference, width, height, pixels, small_edge, validation, overlap_percent)
    del reference, width, height, pixels, small_edge, validation, overlap_percent
    if isinstance(result, FrameReview):
        return result
    raise result


def _attempt(
    reference: Reference, width: int, height: int, pixels: memoryview, small_edge: int | None,
    validation: ValidationModels | None, overlap_percent: Literal[60, 70],
) -> FrameReview | type[Exception]:
    """Consume processing frames before the public wrapper raises a fresh signal."""
    try:
        return _inspect(reference, width, height, pixels, small_edge, validation, overlap_percent)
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
    validation: ValidationModels | None, overlap_percent: Literal[60, 70],
) -> FrameReview:
    if type(overlap_percent) is not int or overlap_percent not in (60, 70):
        raise ValueError
    assets = None
    if validation is not None:
        if type(validation) is not ValidationModels:
            raise ValueError
        assets = validation._verified_bytes()
    if small_edge is not None and (
        type(small_edge) is not int or not 0 < small_edge < reference.settings.long_edge
    ):
        raise ValueError
    request = AnalyzeRequest(token="review", photo="local", profile=reference.profile.profile,
                             width=width, height=height, rgb=pixels)
    view = _pixels(request)
    if view is None:
        raise ValueError
    validator = None
    with view:
        if assets is not None:
            from ._presence import Presence
            from ._reference import _publish_geometry

            validator = Presence(*assets, reference.check)
        image = reference.frame(width, height, view)
    settings = reference.settings
    groups = association_groups(_passes(reference, image, small_edge), settings, reference.check)
    faces = []
    sources = {}
    for group in groups:
        sources[str(len(faces))] = frozenset(face.source for face in group)
        faces.append(_merge(group, settings.weighted))
    decisions = {}
    rejected = {}
    if validator is not None:
        geometry = []
        for face in faces:
            reference.check()
            geometry.append(_publish_geometry(face.box, face.landmarks))
        statuses = validator.classify(image, [box for box, _ in geometry])
        for i, (face, (box, landmarks)) in enumerate(zip(faces, geometry)):
            key = str(i)
            decisions[key] = statuses[i]
            if decisions[key] == "rejected":
                rejected[key] = Observation(
                    box=box, landmarks=landmarks, score=face.score, tier="unusable",
                    vectors={}, missing={reference.space.id: "unavailable"},
                )
    rows = []
    for i, face in enumerate(faces):
        key = str(i)
        observation = rejected[key] if key in rejected else reference._observe(image, face)
        rows.append((key, observation))
    dimensions = {reference.space.id: reference.space.dimension}
    original = _observations(tuple(rows), (), width, height, dimensions, reference.check)
    eligible = {k: v for k, v in original.items() if decisions[k] != "rejected"} if decisions else original
    result = _display(original, MappingProxyType(sources), _suppressed(eligible, reference.check, overlap_percent),
                      MappingProxyType(decisions), overlap_percent)
    reference.check()
    return result
