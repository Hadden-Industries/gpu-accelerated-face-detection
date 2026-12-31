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
class ObservationPair:
    """Two distinct observation IDs in an unordered owner decision."""

    first: str
    second: str


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class PersonConstraint:
    """An observation and a canonical person ID, even if spelled identically."""

    observation: str
    person: str


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Constraints:
    """Owner decisions only. Links and separations join observation IDs.

    Memberships and rejections pair an observation with a canonical person ID
    supplied by the host, which projects off-gallery evidence onto in-scope
    observations. Observation and person IDs have distinct namespaces.
    Links and memberships compose transitively. Negative edges do not.
    """

    links: tuple[ObservationPair, ...] = ()
    separations: tuple[ObservationPair, ...] = ()
    memberships: tuple[PersonConstraint, ...] = ()
    rejections: tuple[PersonConstraint, ...] = ()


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


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class ProposeRequest:
    """Keep the scoped revision and mappings stable until return.

    Supply one photo ID per distinct original after copy and pass deduplication.
    Prototypes select clear, complete owner-confirmed observations by person.
    Supply a nonempty tuple for each represented person. A person omitted
    from prototypes is preserved without attracting any new assignments.
    Only the least ID per reliable burst represents that person. Every
    unresolved prototype competes on similarity without adding support.
    A missing local label inherits consensus or dispute from the original.
    A dispute holds an anonymous component. For confirmed people it flags
    only the affected observations for event review.
    Incremental rows include the additions and applicable established evidence.
    Only reconcile discovers anonymous groups among unmatched clear rows.
    """

    token: str
    profile: str
    revision: str
    policy: str
    rows: Mapping[str, GalleryRow]
    mode: Literal["incremental", "reconcile"]
    prototypes: Mapping[str, tuple[str, ...]]
    pairs: tuple[Pair, ...] = ()
    constraints: Constraints = Constraints()


@dataclass(frozen=True, slots=True, kw_only=True)
class Evidence:
    """Attachment scores a query against its best exemplar. Linkage scores
    two cores identified by real representatives at the time of the join.
    Replay linkage in order from owner components to recover each operand.
    """

    first: str = field(repr=False)
    second: str = field(repr=False)
    score: float
    kind: Literal["attachment", "linkage"]


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Group:
    """All members, including owner links. Only the host can confirm a proposal.

    Person is a supplied ID or None. Anonymous exemplars illustrate the proposal
    and confer no authority on future calls. Owner links have no inferred score.
    """

    person: str | None
    members: tuple[str, ...]
    exemplars: tuple[str, ...]
    scores: tuple[Evidence, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProposalBinding:
    """Echo valid opaque bindings or empty strings for malformed fields."""

    token: str = field(repr=False)
    profile: str = field(repr=False)
    revision: str = field(repr=False)
    operation: Literal["propose"] = field(default="propose", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ProposalCoverage:
    """Total scoped observations and those unable to contribute similarity."""

    total: int
    ineligible: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Proposal(_ProposalBinding):
    """Groups and unassigned partition the rows. Review can flag either set.

    Review reasons identify quality or missing branches, possible repeats,
    unknown events, insufficient support, competing people, narrow margins,
    unavailable examples, low scores, same-photo conflicts or exclusions.
    All thresholds are inclusive, except a tie between people always defers.
    The host must discard stale results and confirm observations individually.
    """

    groups: tuple[Group, ...] = field(repr=False)
    unassigned: tuple[str, ...] = field(repr=False)
    review: Mapping[str, tuple[str, ...]] = field(repr=False)
    coverage: ProposalCoverage
    status: Literal["ok"] = field(default="ok", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ProposeFailure(_ProposalBinding):
    """Bounded refusal without partial assignments."""

    status: FailureStatus
    reason: str
