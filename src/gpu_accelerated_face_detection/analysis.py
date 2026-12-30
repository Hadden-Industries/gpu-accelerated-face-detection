"""Typed face-compute/1 records for one upright original."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol


# Absolute error on the decoded L2 norm allows FP32 normalization roundoff.
# This is neither a match threshold nor a device parity tolerance.
UNIT_NORM_TOLERANCE: Final = 1e-5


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

    token: str
    profile: str
    photo: str
    width: int
    height: int
    rgb: bytes | memoryview = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class AnalysisFailure:
    """Request bindings and a fixed diagnostic, without partial observations."""

    token: str
    profile: str
    photo: str
    status: Literal["cancelled", "invalid-input", "unavailable", "resource-limit", "failed"]
    reason: str
    operation: Literal["analyze"] = field(default="analyze", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """Upright half-open pixel edges and per-space evidence for one detection.

    Optional landmarks are eyes, nose, mouth corners in image-left-first order.
    Use a short lowercase reason code per missing vector (up to 64 ASCII
    letters, digits or hyphens, beginning with a letter).
    """

    box: tuple[float, float, float, float]
    score: float
    tier: str
    vectors: Mapping[str, bytes] = field(repr=False)
    missing: Mapping[str, str]
    landmarks: tuple[tuple[float, float], ...] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Pair:
    """Revisable hint for two different local keys in this photo."""

    first: str
    second: str
    kind: Literal["distinct", "possible-repeat", "unknown"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Analysis:
    """Complete evidence keyed by local IDs. An empty mapping means no faces."""

    token: str
    profile: str
    photo: str
    observations: Mapping[str, Observation]
    pairs: tuple[Pair, ...]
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
