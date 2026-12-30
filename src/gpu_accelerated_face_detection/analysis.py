"""Typed face-compute/1 records for one upright original."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol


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
    contract: Literal["face-compute/1"] = field(default="face-compute/1", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalyzeRequest:
    """Borrow upright packed RGB8 until return. Keep the buffer stable throughout."""

    token: str = field(repr=False)
    profile: str = field(repr=False)
    photo: str = field(repr=False)
    width: int = field(repr=False)
    height: int = field(repr=False)
    rgb: bytes | memoryview = field(repr=False)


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
    operation: Literal["analyze"] = field(default="analyze", init=False)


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


@dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """Revisable hint for two different local keys in this photo."""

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
