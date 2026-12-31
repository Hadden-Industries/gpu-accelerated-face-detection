"""Sparse nominations and whole-union average linkage for explicit rebuilds."""

import heapq
import math
from collections import Counter
from fractions import Fraction

from ._ranking import _dot
from .gallery import Evidence


def event(key, rows):
    """Use one tentative event per original when its burst is unknown."""
    row = rows[key]
    return row.burst, None if row.burst else row.photo


def _slots(cores, rows, contributing, check):
    """Share a vote only between frames with identical discovery conflicts.

    Refine equal frames one active candidate at a time. This compares
    effective exclusions, including photo bystanders, in linear space
    without materializing every pair in a crowded photo.
    """
    frames, by_root, by_photo = {}, {}, {}
    slots = {}
    for core in cores:
        check()
        key = core.clear[0]
        burst = rows[key].burst
        if burst and len(core.members) == 1:
            slots[core] = frames.setdefault((burst, contributing[key]), object())
            by_photo.setdefault(rows[key].photo, []).append(core)
            for root in core.roots:
                by_root[root] = core
        else:
            yield core

    for other in cores:
        check()
        excluded = set()
        for root in other.blocked:
            check()
            if root in by_root:
                excluded.add(by_root[root])
        for photo in other.photos:
            check()
            excluded.update(by_photo.get(photo, ()))
        # A core never excludes itself. Two frames from the same
        # photo thus have distinct sets of exclusions.
        excluded.discard(other)
        split = {}
        for core in excluded:
            check()
            slots[core] = split.setdefault(slots[core], object())

    first = {}
    for core, slot in slots.items():
        check()
        if slot not in first or core.clear[0] < first[slot].clear[0]:
            first[slot] = core
    yield from first.values()


def _nominate(representatives, rows, bursts, contributing, score, check):
    """Nominate mutual top-two or directed top-two with a shared neighbor.

    Each core gets at most two votes, ordered by best real representative
    score then observation ID. Representatives are already unique by burst
    within each candidate. Only interchangeable singleton frames share a
    nomination slot, in both directions. Keep all other copies unassigned,
    since equal scoring vectors never establish an identity.
    """
    slots = tuple(_slots(representatives, rows, contributing, check))
    nearest = {}
    for source in slots:
        candidates = []
        for target in slots:
            check()
            if source == target or source.conflict(target):
                continue
            if bursts[source].keys() == bursts[target].keys():
                continue
            choice = None
            for first in representatives[source]:
                shared = event(first, rows) in bursts[target]
                for second in representatives[target]:
                    check()
                    # The pair must survive dropping shared events from
                    # at least one side, even for two different bursts.
                    if shared and event(second, rows) in bursts[source]:
                        continue
                    candidate = (-score(first, second), second, first)
                    if choice is None or candidate < choice:
                        choice = candidate
            if choice is not None:
                candidates.append((choice, target))
        nearest[source] = {target for _, target in heapq.nsmallest(2, candidates)}

    edges = set()
    for source, neighbors in nearest.items():
        check()
        for target in neighbors:
            if source in nearest[target] or neighbors & nearest[target]:
                edges.add(_edge(source, target))
    return edges


def _edge(left, right):
    """Orient an edge by the minimum clear observation ID, stable across joins."""
    return (left, right) if left.clear[0] < right.clear[0] else (right, left)


def _bursts(keys, rows, check):
    """Keep every clear comparison within its candidate's event."""
    bursts = {}
    for key in keys:
        check()
        bursts.setdefault(event(key, rows), []).append(key)
    return bursts


class _Means:
    """Burst means and their unnormalized sum, used only for priority bounds."""

    def __init__(self, bursts, vectors, weights, check):
        self.events = {}
        self.total = {}
        self.full = {}
        for branch, _ in weights:
            events = self.events[branch] = {}
            for event, batch in bursts.items():
                check()
                events[event] = tuple(
                    math.fsum(values) / len(batch)
                    for values in zip(*(vectors[key][branch] for key in batch))
                )
            total = tuple(map(math.fsum, zip(*events.values())))
            self.total[branch] = total
            self.full[branch] = tuple(x / len(events) for x in total)

    def independent(self, shared, count, check):
        """Bound subtraction error by retaining at least half the events.

        Otherwise summing survivors directly also costs O(len(shared) D).
        """
        result = {}
        for branch, events in self.events.items():
            terms = []
            if count >= len(shared):
                terms.append(self.total[branch])
                for event in shared:
                    check()
                    terms.append(tuple(-x for x in events[event]))
            else:
                for event, vector in events.items():
                    check()
                    if event not in shared:
                        terms.append(vector)
            result[branch] = tuple(math.fsum(values) / count for values in zip(*terms))
        return result


def _shared(left, right, check):
    if len(left) > len(right):
        left, right = right, left
    shared = set()
    for event in left:
        check()
        if event in right:
            shared.add(event)
    return shared


_FULL = 2  # Neither side drops its shared events.


def _estimates(batches, means, weights, check):
    """Order supported orientations by estimated mean, smallest first."""
    shared = _shared(*batches, check)
    estimates = []
    if shared:
        for side, own in enumerate(batches):
            count = len(own) - len(shared)
            if count:
                independent = means[side].independent(shared, count, check)
                estimates.append((_dot(independent, means[1 - side].full, weights), side))
        if not estimates:
            return []
    estimates.append((_dot(means[0].full, means[1].full, weights), _FULL))
    return sorted(estimates)


def _direct_minimum(batches, estimates, guard, score, check):
    """Only omit a reduction when it cannot lower the direct minimum."""
    minimum = math.inf
    for estimate, side in estimates:
        if estimate - guard > minimum:
            break
        if side == _FULL:
            first, second = batches[0].values(), batches[1].values()
        else:
            other = batches[1 - side]
            first, second = [], other.values()
            for event, batch in batches[side].items():
                check()
                if event not in other:
                    first.append(batch)
        minimum = min(minimum, _linkage(first, second, score, check))
    return minimum


def _uniform_linkage(left, right, dot, check):
    """Sum rounded burst-pair means exactly, retaining one-event deductions."""
    numerator, denominator = dot.as_integer_ratio()
    total = Fraction()
    rows, columns = Counter(), Counter()
    for a, first_count in left.items():
        for b, second_count in right.items():
            check()
            pairs = a * b
            # Reproduce the inner fsum rounding before division. Delay the
            # outer rounding until the requested events have been removed.
            mean = Fraction((numerator * pairs / denominator) / pairs)
            rows[a] += mean * second_count
            columns[b] += mean * first_count
            total += mean * (first_count * second_count)
    return total, (rows, columns)


def _uniform_minimum(left, right, total, deductions, check):
    """Subtract shared events from just one side per supported orientation."""
    minimum = float(total) / (len(left) * len(right))
    shared = _shared(left, right, check)
    if shared:
        for own, other, costs in ((left, right, deductions[0]), (right, left, deductions[1])):
            count = len(own) - len(shared)
            if count:
                independent = total
                for event in shared:
                    check()
                    independent -= costs[len(own[event])]
                minimum = min(minimum, float(independent) / (count * len(other)))
    return minimum


def _score_uniform(contenders, floor, uniform, bursts, score, exact, check):
    """Group new uniform contenders by direct dot and unordered full shapes.

    Intern each histogram once this round. Keep scalar tokens per edge and
    expand only one bucket at a time, so a high-degree core never retains
    copies of its histogram or its per-size deductions across its neighbors.
    """
    shapes, tokens, buckets = {}, {}, {}
    for left, right, upper in contenders:
        check()
        if upper < floor or (left, right) in exact or not (uniform[left] and uniform[right]):
            continue
        for core in (left, right):
            if core not in tokens:
                shape = frozenset(uniform[core].items())
                tokens[core] = shapes.setdefault(shape, len(shapes))
        a, b = tokens[left], tokens[right]
        dot = score(left.clear[0], right.clear[0])
        buckets.setdefault((dot, min(a, b), max(a, b)), []).append((left, right))

    for (dot, _, _), edges in buckets.items():
        check()
        first, second = edges[0]
        if tokens[first] > tokens[second]:
            first, second = second, first
        total, deductions = _uniform_linkage(uniform[first], uniform[second], dot, check)
        for left, right in edges:
            check()
            costs = deductions if tokens[left] <= tokens[right] else deductions[::-1]
            exact[left, right] = _uniform_minimum(bursts[left], bursts[right], total, costs, check)


class _ReductionKeys:
    """Identify equivalent numerical reductions within one round.

    Both fsum levels are insensitive to permutation. Preserve multiplicity
    within and across events, including the divisors at both levels. Intern
    each live core once so edge keys never rescan a growing common endpoint.
    """

    def __init__(self, bursts, contributing, check):
        self.bursts = bursts
        self.contributing = contributing
        self.check = check
        self.event_shapes = {}
        self.events = {}
        self.shapes = {}
        self.tokens = {}

    def _endpoint(self, core, shared):
        if core not in self.tokens:
            events = self.events[core] = {}
            for event, batch in self.bursts[core].items():
                vectors = Counter()
                for key in batch:
                    self.check()
                    vectors[self.contributing[key]] += 1
                batch_shape = frozenset(vectors.items())
                events[event] = self.event_shapes.setdefault(batch_shape, len(self.event_shapes))
            shape = frozenset(Counter(events.values()).items())
            self.tokens[core] = self.shapes.setdefault(shape, len(self.shapes))
        dropped = Counter()
        for event in shared:
            self.check()
            dropped[self.events[core][event]] += 1
        return self.tokens[core], frozenset(dropped.items())

    def key(self, left, right, estimates):
        """Each orientation drops events on one side against the full other.

        Their pairing across sides is irrelevant. Symmetric dots allow
        swapping the two complete endpoints, including their deductions.
        """
        # Only disjoint edges have just the full comparison.
        shared = ()
        if len(estimates) > 1:
            shared = _shared(self.bursts[left], self.bursts[right], self.check)
        return frozenset((self._endpoint(left, shared), self._endpoint(right, shared)))


def _score_buckets(contenders, floor, bounds, exact, check):
    """Keep variable-size overlap keys for only one common endpoint at a time.

    Each shared set fits in its distinct opposite core, so all deductions
    in one bucket together fit in linear space. Disjoint keys have fixed size.
    """
    buckets = {}
    for left, right, upper in contenders:
        check()
        if upper < floor:
            continue
        common = None
        if (left, right) not in exact and len(bounds[left, right]) > 1:
            # A growing burst can be expensive even with very few events.
            common = left if len(left.clear) >= len(right.clear) else right
        buckets.setdefault(common, []).append((left, right, upper))
    return buckets.values()


def _linkage(left, right, score, check):
    """Stream direct reference dots in two reductions, including nonedges."""
    def pairs(first, second):
        for a in first:
            for b in second:
                check()
                yield score(a, b)

    return math.fsum(
        math.fsum(pairs(first, second)) / (len(first) * len(second))
        for first in left for second in right
    ) / (len(left) * len(right))


def discover(cores, representatives, rows, vectors, weights, score, cutoff, check):
    """Greedily join compatible adjacent cores by descending inclusive mean.

    The nomination graph contracts after each merge. With N observations of
    total dimension D, at most 2N edges are live. Scan those edges at most
    O(N) times and rebuild only merged means. Accepted joins score each
    cross pair directly at most three times. Ordinary work is O(N²D),
    space O(ND) plus constraints. New bounds scan the smaller event
    set per edge, at most N events across a merged core's neighbors.
    Cache live scalar estimates and scores. Contenders share identical
    reductions within each round's buckets. Distinct near ties or overlaps
    can still require extra direct reductions or a product
    of distinct size counts per distinct uniform bucket each round.
    The lowest direct mean across supported comparisons sets
    admission, priority and published evidence, with ID breaking ties.
    """
    # All required branches have been validated. A zero-weight branch
    # cannot distinguish scores, including after a component contracts.
    contributing = {}
    for core in cores:
        for key in core.clear:
            check()
            contributing[key] = tuple(vectors[key][branch] for branch, weight in weights if weight)
    bursts = {core: _bursts(core.clear, rows, check) for core in cores}
    edges = _nominate(representatives, rows, bursts, contributing, score, check)
    means = {core: _Means(batch, vectors, weights, check) for core, batch in bursts.items()}
    # Each mean performs two fsum/divide steps on vectors with L2 norm
    # <= 1 + 1e-5. Dot products and the nonnegative unit-sum fusion do not
    # amplify that absolute error materially. Allow 64 binary64 steps at
    # unit scale for both paths, including cancellation near a zero cutoff.
    guard = 64 * math.ulp(1.)
    bounds = {}
    exact = {}
    uniform = {}
    for core in cores:
        check()
        identical = all(
            contributing[key] == contributing[core.clear[0]] for key in core.clear
        )
        uniform[core] = Counter(map(len, bursts[core].values())) if identical else None
    while edges:
        contenders = []
        floor = cutoff
        for left, right in edges:
            check()
            if (left, right) in exact:
                upper = lower = exact[left, right]
            else:
                if (left, right) not in bounds:
                    bounds[left, right] = _estimates(
                        (bursts[left], bursts[right]), (means[left], means[right]), weights, check,
                    )
                if not bounds[left, right]:
                    continue
                similarity = bounds[left, right][0][0]
                upper, lower = similarity + guard, similarity - guard
            if upper < floor:
                continue
            contenders.append((left, right, upper))
            floor = max(floor, lower)
        _score_uniform(contenders, floor, uniform, bursts, score, exact, check)
        keys = _ReductionKeys(bursts, contributing, check)
        best = None
        for bucket in _score_buckets(contenders, floor, bounds, exact, check):
            scores = {}
            for left, right, upper in bucket:
                check()
                if upper < floor:
                    continue
                if (left, right) not in exact:
                    estimates = bounds[left, right]
                    key = keys.key(left, right, estimates)
                    if key not in scores:
                        scores[key] = _direct_minimum(
                            (bursts[left], bursts[right]), estimates, guard, score, check,
                        )
                    exact[left, right] = scores[key]
                value = exact[left, right]
                order = (-value, left.clear[0], right.clear[0])
                if value >= cutoff and (best is None or order < best):
                    best = order
                    pair = left, right
                    floor = value
        if best is None:
            break
        left, right = pair
        edges.remove((left, right))
        exact.pop((left, right))
        del bounds[left, right]
        identical = (
            uniform.pop(right) and uniform[left]
            and contributing[left.clear[0]] == contributing[right.clear[0]]
        )
        left.absorb(right, [Evidence(
            first=left.clear[0], second=right.clear[0], score=-best[0], kind="linkage",
        )])
        del means[right]
        del bursts[right]
        bursts[left] = _bursts(left.clear, rows, check)
        uniform[left] = Counter(map(len, bursts[left].values())) if identical else None
        means[left] = _Means(bursts[left], vectors, weights, check)
        updated = set()
        for a, b in edges:
            check()
            if a in (left, right) or b in (left, right):
                exact.pop((a, b), None)
                bounds.pop((a, b), None)
                other = b if a in (left, right) else a
                # Only compatible edges may contribute to the priority
                # bound. New conflicts are permanent under contraction.
                if not left.conflict(other):
                    updated.add(_edge(left, other))
            else:
                updated.add((a, b))
        edges = updated
    return means.keys()
