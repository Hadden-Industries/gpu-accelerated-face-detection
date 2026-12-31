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
    Detection, DetectionReport, Face, ImageResult, Photo, detect, identifier, labels, number,
    rate, require, rows, unique,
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

    Gallery entries are canonical photo IDs with identity truth. Known probes have
    an enrolled identity and a positive outside the probe event and family. Mark
    enrolled identities without such positives unscorable. Unknowns have neither.
    """

    photos: tuple[Photo, ...]
    enrollment: tuple[str, ...]
    gallery: tuple[str, ...]
    probes: tuple[Probe, ...]
    eligible: tuple[str, ...] = ()
    separations: tuple[tuple[str, str], ...] = ()
    cohort: Literal["representative", "challenge"] = "representative"


@dataclass(frozen=True, slots=True, repr=False)
class Hit:
    """Score for one original. Identify the observation on photos with exclusions."""

    photo: str
    score: float
    face: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Query:
    """None means failure, including a missed query. Supply one outcome per probe.

    Include the best eligible score per indexed original, even below cutoff.
    Additional hits are allowed. On restricted photos identify every hit and
    retain a nonexcluded score whenever an eligible label remains. Fully excluded
    originals still supply a row for scope validation. If a required score is
    unavailable, report indexing or query failure instead of silently omitting it.
    """

    face: str
    hits: tuple[Hit, ...] | None


@dataclass(frozen=True, slots=True, repr=False)
class Link:
    """One automatic connection in chronological order before correction."""

    kind: Literal["assignment", "weak", "union", "merge"]
    left: str
    right: str


@dataclass(frozen=True, slots=True, repr=False)
class Run:
    """Complete pre-correction observations, including measured review count and peak bytes.

    Enrolled face IDs and indexed original IDs list successes. Omissions are
    failures. Supply all automatic links in order. Unlinked faces abstained.
    """

    profile: str
    images: tuple[ImageResult, ...]
    enrolled: tuple[str, ...]
    indexed: tuple[str, ...]
    queries: tuple[Query, ...]
    links: tuple[Link, ...]
    reviews: int
    peak_bytes: int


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
    """One scored cross-event attempt, retaining empty pages and failures."""

    face: str
    person: str
    event: str
    kind: str
    available: bool
    relevant: int
    suggestions: tuple[str, ...]
    correct: int
    first_correct: int | None

    @property
    def wrong(self) -> int:
        return len(self.suggestions) - self.correct

    @property
    def score(self) -> Fraction | None:
        return rate(self.correct, min(10, self.relevant))


@dataclass(frozen=True, slots=True, repr=False)
class Search:
    """Macro recall and raw pages. Failed unknowns are gaps, never rejections."""

    pages: tuple[Page, ...]
    unscorable: int
    enrollment: Coverage
    gallery: Coverage

    def _coverage(self, kind: str | None) -> Coverage:
        selected = [p for p in self.pages if kind is None or p.kind == kind]
        return Coverage(sum(p.available for p in selected), len(selected))

    @property
    def overall(self) -> Coverage:
        return self._coverage(None)

    @property
    def known(self) -> Coverage:
        return self._coverage("known")

    @property
    def unknown(self) -> Coverage:
        return self._coverage("unknown")

    @property
    def macro(self) -> Fraction | None:
        scores = defaultdict(list)
        for page in self.pages:
            if page.kind == "known":
                scores[page.person].append(page.score)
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
        return sum(p.kind == "unknown" and p.available and not p.suggestions for p in self.pages)


def _probe_truth(scope: Scope, truth: dict[str, tuple[Photo, Face]]):
    """Derive relevance from labels, before considering the available predictions."""
    labelled = {key for key, (_, face) in truth.items() if face.person is not None}
    enrollment, gallery = unique(scope.enrollment), unique(scope.gallery)
    require(enrollment <= labelled and gallery <= {truth[key][0].id for key in labelled})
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
        restricted = {truth[key][0].id for key in excluded}
        require(restricted <= gallery)
        other = {p.id for p in candidates.values() if p.event != photo.event and p.family != photo.family}
        relevant = {key for key in other if any(
            f.person == face.person and f.id not in excluded for f in candidates[key].faces
        )}
        require(bool(relevant) == (probe.kind == "known"))
        yield probe, excluded, restricted, other, relevant


def _search(scope: Scope, run: Run, cutoff: float, decoded: set[str]) -> Search:
    """Check all submitted scores before excluding observations or truncating pages."""
    truth = labels(scope.photos)
    enrolled, indexed = unique(run.enrolled), unique(run.indexed)
    require(enrolled <= unique(scope.enrollment) and enrolled <= truth.keys())
    require(indexed <= unique(scope.gallery) & decoded)
    require(all(truth[key][0].id in decoded for key in enrolled))
    active = {truth[key][1].person for key in enrolled}
    probes = unique(tuple(p.face for p in rows(scope.probes, Probe)))
    require(unique(tuple(q.face for q in rows(run.queries, Query))) == probes)
    queries = {q.face: q.hits for q in run.queries}
    truth_photo = {p.id: p for p in scope.photos}
    pages = []
    for probe, excluded, restricted, other, relevant in _probe_truth(scope, truth):
        photo, face = truth[probe.face]
        hits = queries[probe.face]
        best = {}
        if hits is not None:
            require(photo.id in decoded)
            require({identifier(h.photo) for h in rows(hits, Hit)} == indexed)
            pending = {key for key in restricted & indexed if any(
                f.person is not None and f.id not in excluded for f in truth_photo[key].faces
            )}
            for hit in hits:
                number(hit.score)
                if hit.face is not None:
                    require(identifier(hit.face) in truth and truth[hit.face][0].id == hit.photo)
                    require(truth[hit.face][1].person is not None)
                else:
                    require(hit.photo not in restricted)
                if hit.face in excluded:
                    continue
                pending.discard(hit.photo)
                if hit.photo in other and hit.score >= cutoff:
                    best[hit.photo] = max(best.get(hit.photo, hit.score), hit.score)
            require(not pending)
        if probe.kind == "unscorable":
            continue
        available = hits is not None and (probe.kind == "unknown" or face.person in active)
        # Match the gallery tie rule after collapsing repeated depictions.
        page = tuple(nsmallest(10, best, key=lambda key: (-best[key], key))) if available else ()
        ranks = [i for i, key in enumerate(page, 1) if key in relevant]
        pages.append(Page(face.id, face.person, photo.event, probe.kind, available, len(relevant),
                          page, len(ranks), ranks[0] if ranks else None))
    return Search(tuple(pages), len(probes) - len(pages), Coverage(len(enrolled), len(scope.enrollment)),
                  Coverage(len(indexed), len(scope.gallery)))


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


@dataclass(frozen=True, slots=True, repr=False)
class Support:
    """Raw cluster support and mean known-query score, without independence assumptions."""

    key: str
    photos: int
    labels: int
    misses: int
    known: int
    unknown: int
    failed_queries: int
    wrong: int
    score: Fraction | None


def _support_rows(scope: Scope, detection: DetectionReport, search: Search,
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
    for page in search.pages:
        pages[getattr(page, by)].append(page)
    result = []
    for key, originals in photos.items():
        scores = [p.score for p in pages[key] if p.kind == "known"]
        result.append(Support(
            key, len(originals), len(faces[key]),
            sum(f not in detection.primary.matched for f in faces[key]),
            len(scores), len(pages[key]) - len(scores), sum(not p.available for p in pages[key]),
            sum(p.wrong for p in pages[key]), mean(scores) if scores else None,
        ))
    return tuple(result)


def score(scope: Scope, run: Run, point: Point) -> Report:
    """Score reviewer-supplied arrays at one fixed operating point."""
    require(type(scope) is Scope and type(run) is Run and type(point) is Point)
    require(type(scope.cohort) is str and scope.cohort in ("representative", "challenge"))
    identifier(run.profile)
    require(type(run.reviews) is int and run.reviews >= 0)
    require(type(run.peak_bytes) is int and run.peak_bytes > 0)
    detection = detect(scope.photos, run.images, point.detection)
    decoded = {i.photo for i in run.images if i.detections is not None}
    search = _search(scope, run, number(point.suggestion), decoded)
    groups = _groups(scope, run, decoded)
    return Report(detection, search, groups, Fraction(100 * run.reviews, len(scope.photos)), run.peak_bytes,
                  _support_rows(scope, detection, search, "event"),
                  _support_rows(scope, detection, search, "person"))


@dataclass(frozen=True, slots=True)
class Actions:
    """Pre-correction connections by mechanism, including contaminated joins."""

    kind: str
    total: int
    wrong: int


@dataclass(frozen=True, slots=True)
class Groups:
    """B-cubed treats abstentions as singletons. Only pure linked faces earn coverage."""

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


def _groups(scope: Scope, run: Run, decoded: set[str]) -> Groups:
    """Replay the complete connection log. Every unlinked eligible face abstained."""
    from networkx.utils import UnionFind

    truth = labels(scope.photos)
    people, pairs = _group_truth(scope, truth)
    eligible = people.keys()
    partitions = UnionFind(eligible)
    pure = people.copy()
    kinds = ("assignment", "weak", "union", "merge")
    totals, errors = Counter(), Counter()
    for link in rows(run.links, Link):
        require(type(link.kind) is str and link.kind in kinds)
        for key in (link.left, link.right):
            require(identifier(key) in eligible and truth[key][0].id in decoded)
        a, b = partitions[link.left], partitions[link.right]
        require(a != b)
        totals[link.kind] += 1
        same = pure[a] is not None and pure[a] == pure[b]
        errors[link.kind] += not same
        partitions.union(a, b)
        pure[partitions[a]] = pure[a] if same else None

    violations = sum(partitions[a] == partitions[b] for a, b in pairs)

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
    return Groups(
        tuple(Actions(k, totals[k], errors[k]) for k in kinds), n,
        sum(size for g, size in sizes.items() if size > 1 and pure[g] is not None),
        sum(size == 1 for size in sizes.values()), sum(pure[g] is None for g in sizes),
        sum(parts > 1 for parts in fragments.values()), violations,
        precision / n if n else None, recall / n if n else None,
    )
def _group_truth(scope: Scope, truth: dict[str, tuple[Photo, Face]]):
    """Known separations must be unique and consistent with labelled identities."""
    eligible = unique(scope.eligible)
    require(eligible <= truth.keys())
    people = {key: truth[key][1].person for key in eligible}
    require(None not in people.values())
    pairs = set()
    for pair in rows(scope.separations, tuple):
        require(len(pair) == 2 and unique(pair) <= eligible)
        a, b = pair
        require(people[a] != people[b] and frozenset(pair) not in pairs)
        pairs.add(frozenset(pair))
    return people, pairs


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
            set(run.enrolled), set(run.indexed), {p.face for p in report.search.pages if p.available})


@dataclass(frozen=True, slots=True, repr=False)
class Frozen:
    """One predeclared comparison. Use fresh held-out cases after inspecting results."""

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
        require(type(heldout.cohort) is str and heldout.cohort == calibration.cohort)
        base = score(calibration, reference_run, self.reference_point)
        trial = score(calibration, candidate_run, self.candidate_point)
        require(reference_run.profile != candidate_run.profile)
        require(not base.detection.failed)
        truth = labels(heldout.photos)
        require(truth.keys().isdisjoint(labels(calibration.photos)))
        for attr in ("id", "event", "family"):
            require({getattr(p, attr) for p in heldout.photos}.isdisjoint(
                getattr(p, attr) for p in calibration.photos
            ))
        # Validate even unscorable and excluded cases before seeing any test predictions.
        for _ in _probe_truth(heldout, truth):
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
        base = score(self.heldout, reference, self.reference_point)
        trial = score(self.heldout, candidate, self.candidate_point)
        supported = self.calibration_within_budget and trial.detection.primary.fp_per_photo <= self.budget
        supported &= all(a <= b for a, b in zip(_support(reference, base), _support(candidate, trial)))
        detection_gain = supported and trial.detection.primary.tp > base.detection.primary.tp
        a, b = base.search, trial.search
        retrieval_gain = (
            supported and a.macro is not None and b.macro > a.macro
            and a.unknown.rate == b.unknown.rate == 1 and b.unknown_rate <= a.unknown_rate
        )
        groups = trial.groups
        group_gain = (supported and groups.correct > base.groups.correct
                      and not (groups.wrong or groups.violations or groups.mixed))
        return Comparison(base, trial, detection_gain, retrieval_gain, group_gain)


def freeze(calibration: Scope, heldout: Scope, reference_run: Run, reference_point: Point,
           candidate_run: Run, candidate_point: Point) -> Frozen:
    """Bind calibration-only operating points and measured FP budget before testing.

    The reviewer supplies the independently selected cutoffs, profile IDs and faithful
    outcomes. Arrays cannot prove their provenance or that the test is untouched.
    """
    return Frozen(calibration, heldout, reference_run, reference_point, candidate_run, candidate_point)
