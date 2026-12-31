"""Typed face-compute/1 records for one upright original."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, Protocol, final

if TYPE_CHECKING:
    from .gallery import Proposal, ProposeFailure, ProposeRequest, RankFailure, Ranking, RankRequest


# Absolute error on the decoded L2 norm allows FP32 normalization roundoff.
# This is neither a match threshold nor a device parity tolerance.
UNIT_NORM_TOLERANCE: Final = 1e-5

# Closed adapter labels keep paths and free-form diagnostics out of evidence.
QualityTier = Literal["clear", "weak", "uncertain", "unusable"]
MissingReason = Literal[
    "missing-landmarks", "incompatible-geometry", "invalid-vector", "occluded",
    "unaligned", "low-quality", "unavailable",
]
FailureStatus = Literal["cancelled", "invalid-input", "unavailable", "resource-limit", "failed"]
FailureStage = Literal[
    "preflight", "profile", "assets", "load", "binding", "rgb", "analysis", "result",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Space:
    """An encoder revision and its normalized little-endian vector layout."""

    id: str
    dimension: int
    layout: Literal["fp32-le"] = "fp32-le"


@dataclass(frozen=True, slots=True, kw_only=True)
class Policy:
    """An ordered weighted score and its named thresholds, fixed by policy ID."""

    id: str
    weights: tuple[tuple[str, float], ...]
    thresholds: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceSettings:
    """Fixed OpenCV reference preprocessing for one comparison profile.

    Downsample only, preserving aspect ratio with area interpolation. Feed
    BGR8 [0,255] to YuNet and SFace. Use alignCrop's five upright pixel
    landmarks in Observation order, 112-square template and linear warp.
    SFace takes no normalized keypoints. Flip only the aligned image.
    Native 1280 tiles at 1024 stride require explicit decimal limits.
    Complete faces must meet the minimum IoU and stay within the maximum
    Euclidean displacement per point as a fraction of the smaller short
    side, both inclusive. With missing landmarks, the four projected
    FP32 box measurement intervals must overlap beyond endpoint contact.
    Weighted comparison uses model scores, with no calibration implied.
    """

    long_edge: int = 1600
    tiles: bool = False
    minimum_iou: float | None = None
    point_tolerance: float | None = None
    weighted: bool = False
    geometry: Literal["upright-five-v1"] = field(default="upright-five-v1", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Description:
    """Immutable discovery record. An unconfigured build has no profile or policy.

    Weights identify assets by name and lowercase SHA-256 digest.
    Only active operations list providers.
    """

    profile: str | None
    detector: str | None
    preprocessing: str | None
    weights: tuple[tuple[str, str], ...]
    spaces: tuple[Space, ...]
    policy: Policy | None
    providers: tuple[str, ...]
    operations: tuple[str, ...]
    reference: ReferenceSettings | None = None
    contract: Literal["face-compute/1"] = field(default="face-compute/1", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class _PixelRequest:
    """Borrow upright packed RGB8 until return. Keep the buffer stable throughout."""

    token: str = field(repr=False)
    profile: str = field(repr=False)
    photo: str = field(repr=False)
    width: int = field(repr=False)
    height: int = field(repr=False)
    rgb: bytes | memoryview = field(repr=False)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AnalyzeRequest(_PixelRequest):
    """Request fresh detection on upright packed RGB8 kept stable until return."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Geometry:
    """Stored upright evidence and its original detector and frame binding.

    Copy revision from the producing profile's reference.geometry. The host
    verifies the original content and associates each record with its ID.
    """

    detector: str
    preprocessing: str
    revision: str
    width: int
    height: int
    box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...] | None = field(repr=False)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ReembedRequest(_PixelRequest):
    """Reuse stored geometry without detection. Keep pixels and IDs stable until return.

    For fresh detection, submit a separate AnalyzeRequest to analyze().
    """

    geometry: Mapping[str, Geometry] = field(repr=False)
    spaces: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Reembedding:
    """One vector or missing reason per ID and requested space.

    Incompatible geometry requires fresh analysis before retrying that ID.
    """

    token: str = field(repr=False)
    profile: str = field(repr=False)
    photo: str = field(repr=False)
    vectors: Mapping[str, Mapping[str, bytes]] = field(repr=False)
    missing: Mapping[str, Mapping[str, MissingReason]] = field(repr=False)
    status: Literal["ok"] = field(default="ok", init=False)
    operation: Literal["reembed"] = field(default="reembed", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisFailure:
    """Report where the operation stopped separately from its recovery category.

    Echo plain string bindings, substituting "" for a non-string binding.
    """

    token: str = field(repr=False)
    profile: str = field(repr=False)
    photo: str = field(repr=False)
    status: FailureStatus
    stage: FailureStage
    reason: str
    operation: Literal["analyze", "reembed"] = "analyze"


@dataclass(frozen=True, slots=True, kw_only=True)
class QualityCues:
    """Native eye separation in pixels and clockwise eye-line roll in degrees.

    Luma (0..255) and Laplacian variance describe the aligned grayscale
    crop. Face size is available from the box. Occlusion remains unknown.
    """

    eye_distance: float
    roll_degrees: float
    mean_luma: float
    laplacian_variance: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """Upright half-open pixel edges and per-space evidence for one detection.

    Optional landmarks are eyes, nose, mouth corners in image-left-first order.
    Use QualityTier independently of detection confidence and one MissingReason
    for each space without a usable vector. Neither field accepts adapter text.
    """

    box: tuple[float, float, float, float]
    score: float
    tier: QualityTier
    vectors: Mapping[str, bytes] = field(repr=False)
    missing: Mapping[str, MissingReason]
    landmarks: tuple[tuple[float, float], ...] | None = field(default=None, repr=False)
    cues: QualityCues | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """Revisable hint for two same-photo keys, local on analysis and durable in a gallery."""

    first: str = field(repr=False)
    second: str = field(repr=False)
    kind: Literal["distinct", "possible-repeat", "unknown"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Analysis:
    """Complete evidence keyed by local IDs. An empty mapping means no faces."""

    token: str = field(repr=False)
    profile: str = field(repr=False)
    photo: str = field(repr=False)
    observations: Mapping[str, Observation] = field(repr=False)
    pairs: tuple[Pair, ...] = field(repr=False)
    status: Literal["ok"] = field(default="ok", init=False)
    operation: Literal["analyze"] = field(default="analyze", init=False)


class Session(Protocol):
    """Serial local calls against one installed profile."""

    def describe(self) -> Description:
        """Discover the active configuration before supplying pixels."""
        ...

    def analyze(self, request: AnalyzeRequest) -> Analysis | AnalysisFailure:
        """Return one complete analysis or a bounded failure."""
        ...

    def reembed(self, request: ReembedRequest) -> Reembedding | AnalysisFailure:
        """Return ID-keyed evidence without redetecting, or a bounded failure."""
        ...

    def rank(self, request: RankRequest) -> Ranking | RankFailure:
        """Rank distinct originals for one selected observation."""
        ...

    def propose(self, request: ProposeRequest) -> Proposal | ProposeFailure:
        """Suggest memberships for one immutable revision without storing them."""
        ...
