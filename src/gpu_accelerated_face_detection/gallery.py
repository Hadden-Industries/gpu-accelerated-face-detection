"""Typed face-compute/1 requests and evidence for a scoped gallery."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from .analysis import FailureStatus, Pair, QualityTier


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class GalleryRow:
    """One observation in an original. Burst evidence is optional and opaque."""

    photo: str
    tier: QualityTier
    vectors: Mapping[str, bytes]
    burst: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Query:
    """The host's selected observation, possibly outside the filtered rows."""

    observation: str
    photo: str
    vectors: Mapping[str, bytes]


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Constraints:
    """Owner decisions only. Links and separations join observation IDs.

    Memberships and rejections pair an observation with a canonical person ID
    supplied by the host, which projects off-gallery evidence onto in-scope
    observations. Observation and person IDs have distinct namespaces.
    Links and memberships compose transitively. Negative edges do not.
    """

    links: tuple[tuple[str, str], ...] = ()
    separations: tuple[tuple[str, str], ...] = ()
    memberships: tuple[tuple[str, str], ...] = ()
    rejections: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class RankRequest:
    """Keep mappings and revision stable until return. Use opaque IDs throughout.

    Policy names the session policy. Only its optional "cutoff" threshold
    applies here (score >= cutoff). Offset counts distinct passing originals.
    The host admits the standalone query. Complete clear and weak candidates
    are searchable. Uncertain and unusable candidates stay out for inspection.
    Pair hints use observation IDs and never establish owner decisions.
    """

    token: str
    profile: str
    revision: str
    policy: str
    query: Query
    rows: Mapping[str, GalleryRow]
    limit: int
    offset: int = 0
    pairs: tuple[Pair, ...] = ()
    constraints: Constraints = Constraints()


@dataclass(frozen=True, slots=True, kw_only=True)
class Match:
    """One passing face and its weighted stored-vector dot product."""

    observation: str = field(repr=False)
    score: float


@dataclass(frozen=True, slots=True, kw_only=True)
class PhotoHit:
    """Best score and all passing faces, descending then ascending by ID."""

    photo: str = field(repr=False)
    score: float
    matches: tuple[Match, ...] = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Coverage:
    """Rows before paging. Exclusions (including self) precede eligibility.

    Total = excluded + ineligible + scored. Passing counts scored faces
    meeting the inclusive cutoff. Photos counts distinct passing originals.
    """

    total: int
    excluded: int
    ineligible: int
    scored: int
    passing: int
    photos: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _RankBinding:
    """Echo valid opaque bindings, with empty strings for malformed fields."""

    token: str = field(repr=False)
    profile: str = field(repr=False)
    revision: str = field(repr=False)
    operation: Literal["rank"] = field(default="rank", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class Ranking(_RankBinding):
    """Complete coverage and one page by descending score then ascending photo ID."""

    hits: tuple[PhotoHit, ...] = field(repr=False)
    coverage: Coverage
    ineligible: Mapping[str, Literal["missing-branch", "uncertain", "unusable"]] = field(repr=False)
    status: Literal["ok"] = field(default="ok", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class RankFailure(_RankBinding):
    """Bounded refusal with no partial scores or gallery evidence."""

    status: FailureStatus
    reason: str
