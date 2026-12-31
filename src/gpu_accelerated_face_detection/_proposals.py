"""Call-local grouping of a host snapshot. No proposal confers identity."""

import math
from asyncio import CancelledError as AsyncCancelledError
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from ._constraints import Contradiction, decisions
from ._linkage import discover, event
from ._ranking import _decode, _dot, _ineligible, _probe, _rows
from ._session import _failure, _gallery_bindings, _release_tracebacks
from .gallery import Evidence, Group, Proposal, ProposalCoverage, ProposeFailure, ProposeRequest


@dataclass(eq=False)
class _Core:
    """One indivisible owner component, later expanded only by checked unions."""

    person: str | None
    roots: set
    blocked: set
    members: list[str] = field(default_factory=list)
    photos: set[str] = field(default_factory=set)
    disputed_event: bool = False
    repeat_candidates: set[str] = field(default_factory=set)
    clear: list[str] = field(default_factory=list)
    weak: list[str] = field(default_factory=list)
    exemplars: tuple[str, ...] = ()
    scores: list[Evidence] = field(default_factory=list)

    def conflict(self, other):
        """Check all owner negatives and keep photos apart outside owner closure."""
        if not self.blocked.isdisjoint(other.roots):
            return "excluded"
        if not self.photos.isdisjoint(other.photos):
            return "same-photo"
        return None

    def absorb(self, other):
        """Consume compatible members. Each caller records its own decision order."""
        self.roots.update(other.roots)
        self.blocked.update(other.blocked)
        self.photos.update(other.photos)
        self.members.extend(other.members)
        self.clear.extend(other.clear)
        # Snapshot indexes can still reference the retired object. Retaining
        # successive prefixes of a growing component would take square space.
        other.roots.clear()
        other.blocked.clear()
        other.photos.clear()
        other.members.clear()
        other.clear.clear()


def _representatives(keys, rows, check, *, confirmed=False):
    """Keep all unresolved confirmed rivals but only one anonymous example per original."""
    selected = {}
    for key in sorted(keys):
        check()
        unit = key if confirmed and rows[key].burst is None else event(key, rows)
        selected.setdefault(unit, key)
    return tuple(selected.values())


def _resolve_events(rows, roots, cores, review, check):
    """Resolve detached rows before nomination, prototype selection and linkage.

    Prefer local evidence. Without it, inherit photo-wide consensus or
    dispute so conflicting bystanders cannot create a new tentative event.
    """
    originals, components = {}, {}
    for key, row in rows.items():
        check()
        if row.burst is not None:
            originals.setdefault(row.photo, set()).add(row.burst)
            components.setdefault((roots[key], row.photo), set()).add(row.burst)
    for key, row in rows.items():
        check()
        root = roots[key]
        labels = components.get((root, row.photo), originals.get(row.photo, ()))
        if len(labels) > 1:
            core = cores[root]
            if core.person is None:
                core.disputed_event = True
            else:
                # Owner membership stands. Only this original needs event review.
                review.setdefault(key, set()).add("unconfirmed-event")
            rows[key] = replace(row, burst=None)
        elif labels and row.burst is None:
            rows[key] = replace(row, burst=next(iter(labels)))


def _snapshot(request, dimensions, weights, check):
    """Validate owner closure and prototype authority before any scoring."""
    if type(request.mode) is not str or request.mode not in ("incremental", "reconcile"):
        raise ValueError
    photos = {}
    rows = _rows(request, dimensions, check, photos)
    roots, people, blocked = decisions(request.constraints, photos, check)
    cores, vectors, review = {}, {}, {}
    photo_counts = Counter()
    for key in sorted(rows):
        check()
        row = rows[key]
        root = roots[key]
        if root not in cores:
            cores[root] = _Core(people.get(root), {root}, blocked.get(root, set()))
        core = cores[root]
        core.members.append(key)
        core.photos.add(row.photo)
        photo_counts[root, row.photo] += 1
        if reason := _ineligible(row, weights):
            review[key] = {reason}
            continue
        vectors[key] = {branch: _decode(row.vectors[branch]) for branch, _ in weights}
        (core.clear if row.tier == "clear" else core.weak).append(key)

    _resolve_events(rows, roots, cores, review, check)
    hints = Counter()
    for pair in request.pairs:
        check()
        left, right = roots[pair.first], roots[pair.second]
        if (pair.kind == "possible-repeat" and left != right
                and right not in cores[left].blocked and not (left in people and right in people)):
            for key in (pair.first, pair.second):
                review.setdefault(key, set()).add("possible-repeat")
            if left in people:
                left, right = right, left
            if right in people:
                hints[left, right] += 1

    # Validated pairs are unique and share a photo. Every cross-component
    # same-photo pair must be hinted, even after owner links expand either side.
    for (left, right), count in hints.items():
        check()
        smaller = min(cores[left].photos, cores[right].photos, key=len)
        for photo in smaller:
            check()
            count -= photo_counts[left, photo] * photo_counts[right, photo]
            if count < 0:
                break
        if count == 0:
            cores[left].repeat_candidates.add(people[right])

    known = {person: cores[root] for root, person in people.items()}
    if not isinstance(request.prototypes, Mapping):
        raise ValueError
    expected = len(request.prototypes)
    seen = set()
    for person in request.prototypes:
        check()
        if type(person) is not str or person not in known or person in seen:
            raise ValueError
        seen.add(person)
        keys = request.prototypes[person]
        if type(keys) is not tuple or not keys:
            raise ValueError
        unique = set()
        for key in keys:
            check()
            if (type(key) is not str or key in unique or key not in vectors
                    or rows[key].tier != "clear" or people.get(roots[key]) != person):
                raise ValueError
            unique.add(key)
        target = known[person]
        target.exemplars = _representatives(keys, rows, check, confirmed=True)
    if len(seen) != expected:
        raise ValueError
    return rows, vectors, review, known, [c for c in cores.values() if c.person is None]


def _winner(query, core, known, rows, score, limits, check):
    """Compare compatible people before cutoff. A weak winner cannot fall through."""
    top = []
    refused = set()
    for person, target in known.items():
        check()
        reason = core.conflict(target)
        if reason and not (reason == "same-photo" and person in core.repeat_candidates):
            refused.add(reason)
            continue
        if not target.exemplars:
            continue
        events = set()
        best = None
        for key in target.exemplars:
            check()
            value = score(query, key)
            if best is None or value > best[0]:
                best = value, key
            if value >= limits["attachment"] and rows[key].burst is not None:
                # Unresolved exemplars compete on score but supply no support.
                events.add(rows[key].photo)
        top.append((-best[0], person, best[1], len(events)))
        top.sort()
        del top[2:]
    if not top:
        if "same-photo" in refused:
            return None, "same-photo"
        return None, "excluded" if refused else "no-example"
    negative, person, key, support = top[0]
    if -negative < limits["attachment"]:
        return None, "below-threshold"
    if len(top) > 1:
        # Rounding the gap before comparison can erase a tiny positive runner.
        runner = top[1][0]
        if runner == negative or math.fsum((runner, -negative, -limits["margin"])) < 0:
            return None, "margin"
    if support < limits["support"]:
        return None, "support"
    # A possible repeat competes on score but still needs owner confirmation.
    if person in core.repeat_candidates:
        return None, "possible-repeat"
    return (known[person], Evidence(first=query, second=key, score=-negative, kind="attachment")), None


def _assign(anonymous, known, rows, score, limits, check, review):
    """Decide against fixed owner examples first. Do not rerank after a conflict.

    All eligible clear members must agree. Only a wholly weak component uses
    weak scores and it cannot initiate a group or participate in discovery.
    For Q eligible queries, P confirmed people and E selected examples this
    costs O(Q(P + ED)) comparisons for total vector width D, plus checks
    against the applicable owner constraints and photo sets.
    """
    pending, novel, retained = [], [], []
    for core in anonymous:
        check()
        if core.disputed_event:
            retained.append(core)
            for key in core.members:
                check()
                review.setdefault(key, set()).add("unconfirmed-event")
            continue
        evidence, reasons, targets = [], set(), set()
        for key in core.clear or core.weak:
            check()
            choice, reason = _winner(key, core, known, rows, score, limits, check)
            if choice:
                target, item = choice
                targets.add(target)
                evidence.append(item)
            else:
                reasons.add(reason)
        if len(targets) == 1 and not reasons:
            pending.append((core, targets.pop(), evidence))
            continue
        if len(targets) > 1:
            reasons.add("competing-people")
        # A partial match holds the owner component even when every
        # remaining query would separately qualify for discovery.
        discoverable = not targets and bool(core.clear) and reasons <= {
            "no-example", "below-threshold", "excluded", "same-photo",
        }
        if discoverable:
            novel.append(core)
        else:
            retained.append(core)
        if not discoverable or reasons & {"excluded", "same-photo"}:
            for key in core.clear or core.weak:
                check()
                review.setdefault(key, set()).update(reasons)

    # Stable ID breaks simultaneous conflicts, clear before weak. No later
    # candidate can bridge two proposed members of an established group.
    for core, target, evidence in sorted(pending, key=lambda x: (not x[0].clear, x[0].members[0])):
        check()
        if reason := core.conflict(target):
            retained.append(core)
            for key in core.members:
                check()
                review.setdefault(key, set()).add(reason)
        else:
            target.absorb(core)
            target.scores.extend(evidence)
    return novel, retained


def _result(cores, rows, review, coverage, bindings, check):
    """Publish a stable partition with detached evidence and no vectors."""
    groups, unassigned = [], []
    for core in cores:
        check()
        if not core.person and len(core.members) == 1:
            unassigned.extend(core.members)
            continue
        exemplars = core.exemplars if core.person else _representatives(core.clear, rows, check)
        groups.append(Group(
            person=core.person, members=tuple(sorted(core.members)), exemplars=exemplars,
            scores=tuple(core.scores),
        ))
    groups.sort(key=lambda group: group.members[0])
    reasons = {}
    for key in sorted(review):
        check()
        reasons[key] = tuple(sorted(review[key]))
    return Proposal(**bindings, groups=tuple(groups), unassigned=tuple(sorted(unassigned)),
                    review=MappingProxyType(reasons), coverage=coverage)


def propose(request, description, dimensions, cancelled):
    """One atomic CPU proposal. No request-derived state survives this call."""
    bindings = _gallery_bindings(request, description, ProposeRequest, ProposeFailure)
    if isinstance(bindings, ProposeFailure):
        return bindings
    check = _probe(cancelled)
    try:
        check()
        policy = description.policy
        try:
            rows, vectors, review, known, anonymous = _snapshot(request, dimensions, policy.weights, check)
        except Contradiction as error:
            _release_tracebacks(error, request)
            return ProposeFailure(**bindings, status="invalid-input", reason="contradictory-constraints")
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            _release_tracebacks(error, request)
            return ProposeFailure(**bindings, status="invalid-input", reason="invalid-gallery")

        def score(left, right):
            return _dot(vectors[left], vectors[right], policy.weights)

        limits = dict(policy.thresholds)
        novel, held = _assign(anonymous, known, rows, score, limits, check, review)
        if request.mode == "reconcile":
            representatives = {}
            for core in novel:
                check()
                representatives[core] = _representatives(core.clear, rows, check)
                for key in core.clear:
                    check()
                    if rows[key].burst is None:
                        review.setdefault(key, set()).add("unconfirmed-event")
            novel = discover(novel, representatives, rows, vectors, policy.weights,
                             score, limits["linkage"], check)
        coverage = ProposalCoverage(total=len(rows), ineligible=len(rows) - len(vectors))
        result = _result([*known.values(), *held, *novel], rows, review, coverage, bindings, check)
        check()
        return result
    except (Exception, AsyncCancelledError) as error:
        status, reason = _failure(error, "propose", request)
        return ProposeFailure(**bindings, status=status, reason=reason)
