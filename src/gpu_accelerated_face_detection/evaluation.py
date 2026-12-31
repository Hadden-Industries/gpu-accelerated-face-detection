"""Offline DEC-009 arithmetic for small, independently labelled pilots.

Install the reference extra. The reviewer owns authorization, canonical originals,
label quality, faithful runner outputs and calibration provenance. Detector and
identity components can be tested independently. Record misses explicitly.
Inspect event/person support, rare guests and challenge cases separately. Sparse
or correlated cases cannot establish a population error rate, even at zero errors.
No result selects a model, qualifies a policy or enables automatic grouping.
"""

from collections import Counter, defaultdict
from dataclasses import InitVar, dataclass, field
from fractions import Fraction
from heapq import nsmallest
from statistics import mean
from typing import Literal

from ._evaluation_detection import (
    Box, Counts, Detection, DetectionReport, Face, ImageResult, Photo, Recall, _rectangle, detect,
    detect_with_unmatched, identifier, labels, number, rate, require, rows, unique,
)

__all__ = (
    "Box", "Face", "Photo", "Detection", "ImageResult", "Recall", "Counts", "DetectionReport",
    "Probe", "Scope", "Extra", "Hit", "Query", "Link", "Run", "Point", "Coverage", "Page",
    "Search", "Report", "Support", "Actions", "Groups", "Comparison", "Frozen",
    "detect", "score", "freeze",
)


@dataclass(frozen=True, slots=True, repr=False)
class Probe:
    """Predeclared identity status and excluded gallery observation IDs."""

    face: str
    kind: Literal["known", "unknown", "unscorable"]
    excluded: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, repr=False)
class Scope:
    """One cohort. Enrollment, grouping and separation keys are labelled face IDs.

    Gallery entries are canonical photo IDs with identity truth or no faces.
    Negatives compete in search but have no labelled indexing attempts. Known probes have
    an enrolled identity and a positive outside the probe event and family. Mark
    enrolled identities without such positives unscorable. Unknowns have neither.
    Enrollment examples of one person are confirmed members even if processing fails.
    Separations are direct, unordered pairs of distinct labelled people by face ID.
    They apply across confirmed members, without chaining negative decisions.
    They restrict search and grouping even outside the eligible placement set.
    Eligible placement targets must be disjoint from enrollment anchors.
    """

    photos: tuple[Photo, ...]
    enrollment: tuple[str, ...]
    gallery: tuple[str, ...]
    probes: tuple[Probe, ...]
    eligible: tuple[str, ...] = ()
    separations: tuple[tuple[str, str], ...] = ()
    cohort: Literal["representative", "challenge"] = "representative"


@dataclass(frozen=True, slots=True, repr=False)
class Extra:
    """Indexed distinct unmatched primary box. Use its observation ID in Hit.face.

    Supply the kept detection's exact box when the original has repeated geometry.
    """

    photo: str
    id: str
    box: Box | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Hit:
    """Score for one indexed observation or a compact maximum for its original."""

    photo: str
    score: float
    face: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Query:
    """None means failure, including a missed query. Supply one outcome per probe.

    Include the maximum over eligible indexed observations per original, even below
    cutoff. Name the winner (ties by face ID) or supply individual scores when
    indexed identities differ, labelled and unmatched observations compete,
    or exclusions remove some but not all indexed observations. Otherwise a
    compact maximum suffices. It may accompany its named winner. Excluded originals
    may be omitted. Optional maxima still describe surviving indexed observations,
    or the full original if none survive. Scores for the same observation must agree.
    """

    face: str
    hits: tuple[Hit, ...] | None


@dataclass(frozen=True, slots=True, repr=False)
class Link:
    """Chronological pre-correction connection between targets or successful anchors."""

    kind: Literal["assignment", "weak", "union", "merge"]
    left: str
    right: str


@dataclass(frozen=True, slots=True, repr=False)
class Run:
    """Complete pre-correction observations, including measured review count and peak bytes.

    Enrolled and indexed face IDs list successes. Every nondisputed gallery face
    is attempted, including repeated depictions. Omissions are failures. Supply
    all automatic links in order. Unlinked eligible faces abstained.

    List every successfully indexed distinct unmatched gallery box in indexed_extras.
    None means unknown, () attests none. Combined trials with probes require
    this inventory whenever any distinct gallery box remains unmatched at primary IoU.
    Repetitions still incur false positives but cannot compete independently. Counts
    cannot verify which boxes yielded vectors or whether reported winners are
    faithful. Leave disputed identities out of the retrieval index and scores.
    """

    profile: str
    images: tuple[ImageResult, ...]
    enrolled: tuple[str, ...]
    indexed_faces: tuple[str, ...]
    queries: tuple[Query, ...]
    links: tuple[Link, ...]
    reviews: int
    peak_bytes: int
    indexed_extras: tuple[Extra, ...] | None = None


@dataclass(frozen=True, slots=True)
class Point:
    """Inclusive confidence and similarity cutoffs supplied from calibration."""

    detection: float
    suggestion: float


@dataclass(frozen=True, slots=True)
class Coverage:
    """Successes against independently fixed attempts."""

    completed: int
    total: int

    @property
    def rate(self) -> Fraction | None:
        return rate(self.completed, self.total)


@dataclass(frozen=True, slots=True, repr=False)
class Page:
    """One attempt. Unscorable probes retain their outcome without a scored page.

    A completed query may still be unavailable through enrollment failure.
    Competition is assessed before the suggestion cutoff.
    """

    face: str
    person: str
    event: str
    kind: str
    completed: bool
    available: bool
    informative: bool
    relevant: int
    suggestions: tuple[str, ...]
    correct: int
    first_correct: int | None
    supported: int

    @property
    def wrong(self) -> int:
        return len(self.suggestions) - self.correct

    @property
    def score(self) -> Fraction | None:
        return rate(self.correct, min(10, self.relevant))

    @property
    def supported_score(self) -> Fraction | None:
        """Credit only originals whose winning depiction matches the query person."""
        return rate(self.supported, min(10, self.relevant))


@dataclass(frozen=True, slots=True, repr=False)
class Search:
    """Macro recall and raw pages. Unknowns with no competition cannot show rejection."""

    attempts: tuple[Page, ...]
    enrollment: Coverage
    gallery: Coverage
    gallery_faces: Coverage

    @property
    def pages(self) -> tuple[Page, ...]:
        return tuple(p for p in self.attempts if p.kind != "unscorable")

    @property
    def unscorable(self) -> int:
        return len(self.attempts) - len(self.pages)

    @property
    def all_attempts(self) -> Coverage:
        """Query completion across all probes, independently of enrollment."""
        return Coverage(sum(p.completed for p in self.attempts), len(self.attempts))

    def _coverage(self, kind: str | None) -> Coverage:
        selected = [p for p in self.pages if kind is None or p.kind == kind]
        return Coverage(sum(p.available for p in selected), len(selected))

    @property
    def overall(self) -> Coverage:
        """Availability across scorable known and unknown probes."""
        return self._coverage(None)

    @property
    def known(self) -> Coverage:
        return self._coverage("known")

    @property
    def unknown(self) -> Coverage:
        return self._coverage("unknown")

    @property
    def informative_unknown(self) -> Coverage:
        """Successful unknown probes with competition over all frozen unknown probes."""
        return Coverage(sum(p.kind == "unknown" and p.informative for p in self.pages),
                        self.unknown.total)

    @property
    def macro(self) -> Fraction | None:
        return self._macro("score")

    @property
    def supported_macro(self) -> Fraction | None:
        return self._macro("supported_score")

    def _macro(self, metric: str) -> Fraction | None:
        scores = defaultdict(list)
        for page in self.pages:
            if page.kind == "known":
                scores[page.person].append(getattr(page, metric))
        return mean(map(mean, scores.values())) if scores else None

    @property
    def unknown_rate(self) -> Fraction | None:
        """Observed suggestions over all frozen probes. Failures are separately counted gaps."""
        return rate(sum(p.kind == "unknown" and bool(p.suggestions) for p in self.pages),
                    self.unknown.total)

    @property
    def suggestions(self) -> int:
        return sum(len(p.suggestions) for p in self.pages)

    @property
    def wrong(self) -> int:
        return sum(p.wrong for p in self.pages)

    @property
    def empty_known(self) -> int:
        return sum(p.kind == "known" and not p.suggestions for p in self.pages)

    @property
    def empty_unknown(self) -> int:
        """Raw empty pages, including successful queries without competition."""
        return sum(p.kind == "unknown" and p.available and not p.suggestions for p in self.pages)


@dataclass(slots=True, repr=False)
class _Decisions:
    members: dict[str, list[str]]
    excluded: dict[str, set[str]]

    def blocked(self, face: str) -> set[str]:
        return {other for member in self.members.get(face, (face,))
                for key in self.excluded.get(member, ()) for other in self.members.get(key, (key,))}


def _decisions(scope: Scope, truth: dict[str, tuple[Photo, Face]]) -> _Decisions:
    """Only enrollment supplies confirmed links. Preserve direct decisions for counting."""
    enrollment = unique(scope.enrollment)
    require(enrollment <= truth.keys())
    confirmed = defaultdict(list)
    for key in scope.enrollment:
        person = truth[key][1].person
        require(person is not None)
        confirmed[person].append(key)
    members = {key: group for group in confirmed.values() for key in group}
    excluded = defaultdict(set)
    for pair in rows(scope.separations, tuple):
        require(len(pair) == 2 and unique(pair) <= truth.keys())
        a, b = pair
        people = {truth[a][1].person, truth[b][1].person}
        require(len(people) == 2 and None not in people and b not in excluded[a])
        excluded[a].add(b)
        excluded[b].add(a)
    return _Decisions(members, excluded)


def _probe_truth(scope: Scope, truth: dict[str, tuple[Photo, Face]], decisions: _Decisions):
    """Derive relevance from labels, before considering the available predictions."""
    labelled = {key for key, (_, face) in truth.items() if face.person is not None}
    enrollment, gallery = decisions.members.keys(), unique(scope.gallery)
    require(gallery <= {p.id for p in scope.photos if not p.faces or any(f.id in labelled for f in p.faces)})
    people = {truth[key][1].person for key in enrollment}
    probes = unique(tuple(p.face for p in rows(scope.probes, Probe)))
    require(probes <= labelled - enrollment)
    candidates = {p.id: p for p in scope.photos if p.id in gallery}
    for probe in scope.probes:
        photo, face = truth[probe.face]
        require(type(probe.kind) is str and probe.kind in ("known", "unknown", "unscorable"))
        unknown = probe.kind == "unknown"
        require(unknown == (face.person not in people))
        excluded = unique(probe.excluded)
        require(excluded <= truth.keys())
        require(all(truth[key][0].id in gallery for key in excluded))
        excluded.update(decisions.blocked(probe.face))
        other = {p.id for p in candidates.values() if p.event != photo.event and p.family != photo.family}
        relevant = {key for key in other if any(
            f.person == face.person and f.id not in excluded for f in candidates[key].faces
        )}
        require(bool(relevant) == (probe.kind == "known"))
        yield probe, excluded, other, relevant


def _winners(hits, indexed, other, excluded, people):
    """Validate before filtering. Reduce each eligible original without favouring truth."""
    scores = defaultdict(dict)
    for hit in rows(hits, Hit):
        require(identifier(hit.photo) in indexed)
        if hit.face is not None:
            require(identifier(hit.face) in indexed[hit.photo])
        values = scores[hit.photo]
        require(values.setdefault(hit.face, number(hit.score)) == hit.score)

    winners = {}
    for photo, faces in indexed.items():
        values = scores[photo]
        survivors = faces - excluded
        eligible = photo in other and bool(survivors)
        compact = values.pop(None, None)
        # Event and family filters affect page eligibility only. When every
        # observation is excluded, check optional evidence against the full photo.
        candidates = survivors or faces
        scored = candidates & values.keys()
        if scored:
            winner = min(scored, key=lambda f: (-values[f], f))
            highest = values[winner]
            if compact is None or compact == highest:
                if eligible:
                    winners[photo] = (highest, people.get(winner))
                continue
            require(compact > highest and scored != candidates)
        if compact is None:
            require(not eligible)
            continue
        # A supplied maximum without a matching named winner must be unambiguous
        # even when the probe's event or family keeps it off the page.
        identities = {people.get(f) for f in candidates}
        require(candidates == faces and len(identities) == 1)
        if eligible:
            winners[photo] = (compact, identities.pop())
    return winners


def _extras(run: Run, gallery: set[str], truth: dict[str, tuple[Photo, Face]],
            detection: DetectionReport, unmatched: dict[str, set[Box]], *, required: bool) -> tuple[Extra, ...]:
    """Only distinct unmatched geometry may compete, even on a negative original."""
    if run.indexed_extras is None:
        require(not required or not any(unmatched.get(photo) for photo in gallery))
        return ()
    extras = rows(run.indexed_extras, Extra)
    require(unique(tuple(e.id for e in extras)).isdisjoint(truth))
    fp = dict(detection.primary.fp_by_photo)
    declared = Counter()
    sources = set()
    for extra in extras:
        photo = identifier(extra.photo)
        require(photo in gallery and photo in unmatched)
        declared[photo] += 1
        require(declared[photo] <= len(unmatched[photo]))
        if extra.box is None:
            require(fp[photo] == len(unmatched[photo]))
        else:
            _rectangle(extra.box)
            require(extra.box in unmatched[photo] and (photo, extra.box) not in sources)
            sources.add((photo, extra.box))
    return extras


@dataclass(slots=True, repr=False)
class _Processing:
    """Validated original and labelled face outcomes, before extra competitors."""

    decoded: set[str]
    anchors: set[str]
    enrolled: set[str]
    gallery_photo: dict[str, str]
    indexed: set[str]

    def coverage(self, faces) -> tuple[Coverage, Coverage, Coverage]:
        anchors = self.anchors.intersection(faces)
        attempts = self.gallery_photo.keys() & faces
        successful = attempts & self.indexed
        return (
            Coverage(len(anchors & self.enrolled), len(anchors)),
            Coverage(len({self.gallery_photo[f] for f in successful}),
                     len({self.gallery_photo[f] for f in attempts})),
            Coverage(len(successful), len(attempts)),
        )


def _search(scope: Scope, run: Run, cutoff: float, observed: frozenset[str],
            truth: dict[str, tuple[Photo, Face]], decisions: _Decisions,
            detection: DetectionReport, unmatched: dict[str, set[Box]], processing: _Processing,
            *, combined: bool) -> Search:
    """Check all submitted scores before excluding observations or truncating pages."""
    enrolled, indexed_faces = processing.enrolled, processing.indexed
    gallery = unique(scope.gallery)
    require(enrolled <= processing.anchors & observed)
    require(indexed_faces <= processing.gallery_photo.keys() & observed)
    indexed = defaultdict(set)
    for key in indexed_faces:
        indexed[truth[key][0].id].add(key)
    people = {key: truth[key][1].person for key in indexed_faces}
    for extra in _extras(run, gallery, truth, detection, unmatched, required=combined and bool(scope.probes)):
        indexed[extra.photo].add(extra.id)
    active = {truth[key][1].person for key in enrolled}
    probes = unique(tuple(p.face for p in rows(scope.probes, Probe)))
    require(unique(tuple(q.face for q in rows(run.queries, Query))) == probes)
    queries = {q.face: q.hits for q in run.queries}
    pages = []
    for probe, excluded, other, relevant in _probe_truth(scope, truth, decisions):
        photo, face = truth[probe.face]
        hits = queries[probe.face]
        winners = {}
        if hits is not None:
            require(probe.face in observed)
            winners = _winners(hits, indexed, other, excluded, people)
        available = hits is not None and (probe.kind == "unknown" or face.person in active)
        # Match the gallery tie rule after collapsing repeated depictions.
        passing = (key for key, (score, _) in winners.items() if score >= cutoff)
        page = ()
        if available and probe.kind != "unscorable":
            page = tuple(nsmallest(10, passing, key=lambda key: (-winners[key][0], key)))
        ranks = [i for i, key in enumerate(page, 1) if key in relevant]
        supported = sum(winners[key][1] == face.person for key in page)
        pages.append(Page(face.id, face.person, photo.event, probe.kind, hits is not None, available,
                          available and bool(winners), len(relevant), page, len(ranks),
                          ranks[0] if ranks else None, supported))
    return Search(tuple(pages), *processing.coverage(truth.keys()))


@dataclass(frozen=True, slots=True, repr=False)
class Report:
    """Observed counts and costs for this cohort, never a qualification."""

    detection: DetectionReport
    search: Search
    groups: Groups
    reviews_per_100: Fraction
    peak_bytes: int
    by_event: tuple[Support, ...]
    by_person: tuple[Support, ...]
    cohort: Literal["representative", "challenge"]


@dataclass(frozen=True, slots=True, repr=False)
class Support:
    """Raw cluster support and mean known-query score, without independence assumptions.

    False positives belong to events. Both counts are None for person rows.
    Decode counts originals. Enrollment and gallery_faces count labelled attempts.
    Gallery counts distinct originals with a labelled attempt in this row, credited
    only when at least one of those attempts succeeds.
    All probes count, including unscorable ones. Only incomplete queries fail.
    Enrollment blocks a completed query when its page remains unavailable.
    Wrong counts search suggestions only. Placement counts partition eligible
    targets by final group purity or abstention, excluding enrollment anchors.
    Actions count links at replay time by their actual endpoints, including
    anchors. Violations count original separation pairs joined in the final
    partition by the separated endpoints. Each fact counts once per distinct
    endpoint row, so rows can overlap. Neither counts all affected targets.
    """

    key: str
    photos: int
    labels: int
    misses: int
    primary_fp: int | None
    strict_fp: int | None
    decode: Coverage
    enrollment: Coverage
    gallery: Coverage
    gallery_faces: Coverage
    known: int
    unknown: int
    unscorable: int
    failed_queries: int
    enrollment_blocked: int
    wrong: int
    score: Fraction | None
    placement_eligible: int
    placement_correct: int
    placement_abstentions: int
    placement_contaminated: int
    actions: tuple[Actions, ...]
    violations: int

    @property
    def all_attempts(self) -> Coverage:
        total = self.known + self.unknown + self.unscorable
        return Coverage(total - self.failed_queries, total)


_Placement = Literal["correct", "abstained", "contaminated"]


def _support_rows(scope: Scope, detection: DetectionReport, search: Search, processing: _Processing,
                  placements: dict[str, _Placement], joins: dict[str, _JoinCounts],
                  by: Literal["event", "person"]) -> tuple[Support, ...]:
    """Count repeated depictions separately from canonical originals."""
    photos, faces, pages = defaultdict(set), defaultdict(list), defaultdict(list)
    for photo in scope.photos:
        if by == "event":
            photos[photo.event].add(photo.id)
        for face in photo.faces:
            key = photo.event if by == "event" else face.person
            if key is not None:
                photos[key].add(photo.id)
                faces[key].append(face.id)
    for page in search.attempts:
        pages[getattr(page, by)].append(page)
    if by == "event":
        primary = dict(detection.primary.fp_by_photo)
        strict = dict(detection.strict.fp_by_photo)
    result = []
    for key, originals in photos.items():
        scores = [p.score for p in pages[key] if p.kind == "known"]
        outcomes = Counter(placements[f] for f in faces[key] if f in placements)
        counts = joins.get(key) or _JoinCounts()
        result.append(Support(
            key, len(originals), len(faces[key]),
            sum(f not in detection.primary.matched for f in faces[key]),
            sum(primary[p] for p in originals) if by == "event" else None,
            sum(strict[p] for p in originals) if by == "event" else None,
            Coverage(len(originals & processing.decoded), len(originals)),
            *processing.coverage(faces[key]),
            len(scores), sum(p.kind == "unknown" for p in pages[key]),
            sum(p.kind == "unscorable" for p in pages[key]),
            sum(not p.completed for p in pages[key]),
            sum(p.completed and not p.available for p in pages[key]),
            sum(p.wrong for p in pages[key]), mean(scores) if scores else None,
            outcomes.total(), outcomes["correct"], outcomes["abstained"], outcomes["contaminated"],
            counts.actions(), counts.violations,
        ))
    return tuple(result)


def score(scope: Scope, run: Run, point: Point) -> Report:
    """Independent component trial. Identity inputs may use any decoded labelled face.

    Use freeze and Frozen.compare for end-to-end trials tied to detector matches.
    """
    return _score(scope, run, point, combined=False)


def _score(scope: Scope, run: Run, point: Point, *, combined: bool) -> Report:
    require(type(scope) is Scope and type(run) is Run and type(point) is Point)
    require(type(scope.cohort) is str and scope.cohort in ("representative", "challenge"))
    identifier(run.profile)
    require(type(run.reviews) is int and run.reviews >= 0)
    require(type(run.peak_bytes) is int and run.peak_bytes > 0)
    detection, unmatched = detect_with_unmatched(scope.photos, run.images, point.detection)
    decoded = {i.photo for i in run.images if i.detections is not None}
    observed = detection.primary.matched
    if not combined:
        observed = frozenset(f.id for p in scope.photos if p.id in decoded for f in p.faces)
    truth = labels(scope.photos)
    decisions = _decisions(scope, truth)
    gallery = unique(scope.gallery)
    attempts = {key: p.id for key, (p, f) in truth.items() if p.id in gallery and f.person is not None}
    processing = _Processing(decoded, set(decisions.members), unique(run.enrolled),
                             attempts, unique(run.indexed_faces))
    search = _search(scope, run, number(point.suggestion), observed, truth, decisions,
                     detection, unmatched, processing, combined=combined)
    groups, placements, events, people = _groups(scope, run, observed, truth, decisions, combined=combined)
    return Report(detection, search, groups, Fraction(100 * run.reviews, len(scope.photos)), run.peak_bytes,
                  _support_rows(scope, detection, search, processing, placements, events, "event"),
                  _support_rows(scope, detection, search, processing, placements, people, "person"), scope.cohort)


@dataclass(frozen=True, slots=True)
class Actions:
    """Pre-correction connections by mechanism, including contaminated joins."""

    kind: str
    total: int
    wrong: int


@dataclass(frozen=True, slots=True)
class Groups:
    """Coverage, abstentions, splits and B-cubed use eligible targets only.

    Abstentions are singletons. All confirmed anchors participate in purity and
    violations. Only successful anchors can receive new links. Only pure links earn credit.
    """

    actions: tuple[Actions, ...]
    eligible: int
    correct: int
    abstentions: int
    mixed: int
    splits: int
    violations: int
    precision: Fraction | None
    recall: Fraction | None

    @property
    def wrong(self) -> int:
        return sum(a.wrong for a in self.actions)

    @property
    def coverage(self) -> Fraction | None:
        return rate(self.correct, self.eligible)


_KINDS = ("assignment", "weak", "union", "merge")


@dataclass(slots=True)
class _JoinCounts:
    """Accumulate the same replay facts for the whole run and each endpoint row."""

    totals: Counter[str] = field(default_factory=Counter)
    errors: Counter[str] = field(default_factory=Counter)
    violations: int = 0

    def actions(self) -> tuple[Actions, ...]:
        return tuple(Actions(k, self.totals[k], self.errors[k]) for k in _KINDS)


def _groups(scope: Scope, run: Run, observed: frozenset[str],
            truth: dict[str, tuple[Photo, Face]], decisions: _Decisions, *,
            combined: bool) -> tuple[Groups, dict[str, _Placement],
                                     dict[str, _JoinCounts], dict[str, _JoinCounts]]:
    """Replay once for action errors and final outcomes of all eligible targets."""
    from networkx.utils import UnionFind

    people = _group_truth(scope, truth)
    eligible = people.keys()
    endpoints = eligible | set(run.enrolled)
    if combined:
        # A failed gallery target still counts as an abstention, never a link endpoint.
        gallery = set(scope.gallery)
        endpoints -= {key for key in eligible - set(run.indexed_faces) if truth[key][0].id in gallery}
    members = eligible | decisions.members.keys()
    partitions = UnionFind(members)
    pure = {key: truth[key][1].person for key in members}
    for key, group in decisions.members.items():
        if key != group[0]:
            partitions.union(key, group[0])
    linked = set()
    overall = _JoinCounts()
    events: defaultdict[str, _JoinCounts] = defaultdict(_JoinCounts)
    identities: defaultdict[str, _JoinCounts] = defaultdict(_JoinCounts)

    def affected(left: str, right: str):
        yield overall
        p, f = truth[left]
        q, g = truth[right]
        for event in {p.event, q.event}:
            yield events[event]
        for person in {f.person, g.person}:
            assert person is not None  # All members have identity truth.
            yield identities[person]

    for link in rows(run.links, Link):
        require(type(link.kind) is str and link.kind in _KINDS)
        for key in (link.left, link.right):
            require(identifier(key) in endpoints and key in observed)
            linked.add(key)
        a, b = partitions[link.left], partitions[link.right]
        require(a != b)
        same = pure[a] is not None and pure[a] == pure[b]
        for row in affected(link.left, link.right):
            row.totals[link.kind] += 1
            row.errors[link.kind] += not same
        partitions.union(a, b)
        pure[partitions[a]] = pure[a] if same else None

    for a, b in scope.separations:
        if a in members and b in members and partitions[a] == partitions[b]:
            for row in affected(a, b):
                row.violations += 1
    mixed = sum(pure[g] is None for g in {partitions[key] for key in endpoints})

    # The contingency table avoids a scan of all faces per cluster or person.
    cells = Counter((partitions[key], person) for key, person in people.items())
    sizes, counts = Counter(), Counter(people.values())
    fragments = Counter()
    for (group, person), n in cells.items():
        sizes[group] += n
        fragments[person] += 1
    n = len(eligible)
    precision = sum(Fraction(c * c, sizes[g]) for (g, _), c in cells.items())
    recall = sum(Fraction(c * c, counts[p]) for (_, p), c in cells.items())
    # A later weak link can contaminate every target placed earlier in the group.
    placements: dict[str, _Placement] = {}
    for key in eligible:
        if key not in linked:
            placements[key] = "abstained"
        else:
            placements[key] = "contaminated" if pure[partitions[key]] is None else "correct"
    outcomes = Counter(placements.values())
    return Groups(
        overall.actions(), n,
        outcomes["correct"], outcomes["abstained"], mixed,
        sum(parts > 1 for parts in fragments.values()), overall.violations,
        precision / n if n else None, recall / n if n else None,
    ), placements, events, identities


def _group_truth(scope: Scope, truth: dict[str, tuple[Photo, Face]]):
    """Placement eligibility is fixed before scoring."""
    eligible = unique(scope.eligible)
    require(eligible <= truth.keys() and eligible.isdisjoint(scope.enrollment))
    people = {key: truth[key][1].person for key in eligible}
    require(None not in people.values())
    return people


@dataclass(frozen=True, slots=True, repr=False)
class Comparison:
    """Component improvements only. No combined winner, signoff or activation."""

    reference: Report
    candidate: Report
    detection_gain: bool
    retrieval_gain: bool
    group_gain: bool


def _support(run: Run, report: Report) -> tuple[set[str], ...]:
    """Identity of each successful attempt prevents swapping easier cases for failures."""
    return ({image.photo for image in run.images if image.detections is not None},
            set(run.enrolled), set(run.indexed_faces), {p.face for p in report.search.attempts if p.completed})


@dataclass(frozen=True, slots=True, repr=False)
class Frozen:
    """End-to-end calibration and test runs require primary detector matches for
    every enrollment, indexed labelled face, successful query and automatic link
    endpoint. Linked gallery targets must also have been indexed successfully.
    Use fresh held-out cases after inspecting results.
    """

    calibration: InitVar[Scope]
    heldout: Scope
    reference_run: InitVar[Run]
    reference_point: Point
    candidate_run: InitVar[Run]
    candidate_point: Point
    reference_profile: str = field(init=False)
    candidate_profile: str = field(init=False)
    budget: Fraction = field(init=False)
    calibration_within_budget: bool = field(init=False)

    def __post_init__(self, calibration: Scope, reference_run: Run, candidate_run: Run) -> None:
        """Derive the budget and profile binding solely from the two calibration runs."""
        heldout = self.heldout
        require(type(calibration) is Scope and type(heldout) is Scope)
        require(type(heldout.cohort) is str and heldout.cohort in ("representative", "challenge"))
        require(calibration.cohort == "representative" or heldout.cohort == calibration.cohort)
        base = _score(calibration, reference_run, self.reference_point, combined=True)
        trial = _score(calibration, candidate_run, self.candidate_point, combined=True)
        require(reference_run.profile != candidate_run.profile)
        require(not base.detection.failed)
        truth = labels(heldout.photos)
        require(truth.keys().isdisjoint(labels(calibration.photos)))
        for attr in ("id", "event", "family"):
            require({getattr(p, attr) for p in heldout.photos}.isdisjoint(
                getattr(p, attr) for p in calibration.photos
            ))
        # Validate even unscorable and excluded cases before seeing any test predictions.
        for _ in _probe_truth(heldout, truth, _decisions(heldout, truth)):
            pass
        _group_truth(heldout, truth)
        budget = base.detection.primary.fp_per_photo
        within = not trial.detection.failed and trial.detection.primary.fp_per_photo <= budget
        object.__setattr__(self, "reference_profile", reference_run.profile)
        object.__setattr__(self, "candidate_profile", candidate_run.profile)
        object.__setattr__(self, "budget", budget)
        object.__setattr__(self, "calibration_within_budget", within)

    def compare(self, reference: Run, candidate: Run) -> Comparison:
        """Evaluate both complete runs on the same truth, including failed attempts."""
        require(type(reference) is Run and type(candidate) is Run)
        require(identifier(reference.profile) == self.reference_profile)
        require(identifier(candidate.profile) == self.candidate_profile)
        base = _score(self.heldout, reference, self.reference_point, combined=True)
        trial = _score(self.heldout, candidate, self.candidate_point, combined=True)
        supported = self.calibration_within_budget and trial.detection.primary.fp_per_photo <= self.budget
        supported &= all(a <= b for a, b in zip(_support(reference, base), _support(candidate, trial)))
        detection_gain = supported and trial.detection.primary.tp > base.detection.primary.tp
        a, b = base.search, trial.search
        retrieval_gain = (
            supported and a.macro is not None and b.macro > a.macro
            and b.supported_macro > a.supported_macro
            and a.informative_unknown.rate == b.informative_unknown.rate == 1
            and b.unknown_rate <= a.unknown_rate
        )
        groups = trial.groups
        group_gain = (supported and groups.correct > base.groups.correct
                      and not (groups.wrong or groups.violations or groups.mixed))
        return Comparison(base, trial, detection_gain, retrieval_gain, group_gain)


def freeze(calibration: Scope, heldout: Scope, reference_run: Run, reference_point: Point,
           candidate_run: Run, candidate_point: Point) -> Frozen:
    """Bind calibration-only operating points and measured FP budget before testing.

    Representative calibration can also score a disjoint challenge cohort. Each
    comparison reports one held-out cohort separately.
    The reviewer supplies the independently selected cutoffs, profile IDs and faithful
    outcomes. Arrays cannot prove their provenance or that the test is untouched.
    """
    return Frozen(calibration, heldout, reference_run, reference_point, candidate_run, candidate_point)
