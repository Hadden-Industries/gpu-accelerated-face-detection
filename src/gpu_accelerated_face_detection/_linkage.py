"""Sparse nominations and whole-union average linkage for explicit rebuilds."""

import heapq
import math
from collections import Counter
from fractions import Fraction

from ._ranking import _dot
from .gallery import Evidence


def _has_independent_event(left, right):
    """At least one orientation needs an event absent from the other core."""
    return left.keys() != right.keys()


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
            if not _has_independent_event(bursts[source], bursts[target]):
                continue
            choice = None
            for first in representatives[source]:
                for second in representatives[target]:
                    check()
                    event = rows[second].burst
                    if event and event == rows[first].burst:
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
    """Partition a clear core, treating unknowns as tentative individual units."""
    bursts = {}
    for key in keys:
        check()
        event = rows[key].burst
        bursts.setdefault((event, None if event else key), []).append(key)
    return bursts


def _mean(bursts, vectors, weights, check):
    """Average each burst first, then its peers, without normalization.

    By bilinearity the dot of two such means includes every strong cross
    pair, including nonedges, with equal mass per burst pair. Use binary64
    fsum per coordinate for priority only. Last-bit rounding can differ
    from averaging dots, so this score never authorizes a merge.
    """
    result = {}
    for branch, _ in weights:
        means = []
        for batch in bursts.values():
            check()
            means.append(tuple(
                math.fsum(values) / len(batch)
                for values in zip(*(vectors[key][branch] for key in batch))
            ))
        result[branch] = tuple(math.fsum(values) / len(means) for values in zip(*means))
    return result


def _comparisons(left, right, check, sizes=None):
    """Keep the full comparison and count shared events on one side at a time.

    Every available orientation must support the join. With no independent
    event on either side there is no supported comparison. Unknown events
    have observation-specific keys, so only reliable events can overlap.
    """
    if not _has_independent_event(left, right):
        return
    # Uniform cores need only the number of bursts of each size. Reuse
    # the full histograms and discount shared events on just one side.
    full = sizes or (left.values(), right.values())
    shared = left.keys() & right.keys()
    if not shared:
        yield full
        return
    for side, own in enumerate((left, right)):
        if len(own) == len(shared):
            continue
        if sizes:
            independent = sizes[side].copy()
            for event in shared:
                check()
                size = len(own[event])
                independent[size] -= 1
                if not independent[size]:
                    del independent[size]
        else:
            independent = []
            for event, batch in own.items():
                check()
                if event not in shared:
                    independent.append(batch)
        yield independent, full[1 - side]
    yield full


def _uniform_linkage(left, right, dot, check):
    """Reproduce both fsum/divide steps for one dot and two size histograms."""
    numerator, denominator = dot.as_integer_ratio()
    total = Fraction()
    for a, first_count in left.items():
        for b, second_count in right.items():
            check()
            pairs = a * b
            # Round the exact repeated sum before dividing. Weight each
            # rounded mean exactly until the outer fsum would round it.
            mean = (numerator * pairs / denominator) / pairs
            total += Fraction(mean) * (first_count * second_count)
    return float(total) / (left.total() * right.total())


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
    space O(ND) plus constraints. Overlap or indistinguishable competitors
    can add direct comparisons when a core changes. Cache only live
    contenders. The lowest direct mean across supported comparisons sets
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
    means = {core: _mean(batch, vectors, weights, check) for core, batch in bursts.items()}
    # Each mean performs two fsum/divide steps on vectors with L2 norm
    # <= 1 + 1e-5. Dot products and the nonnegative unit-sum fusion do not
    # amplify that absolute error materially. Allow 64 binary64 steps at
    # unit scale for both paths, including cancellation near a zero cutoff.
    guard = 64 * math.ulp(1.)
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
                similarity = _dot(means[left], means[right], weights)
                upper, lower = similarity + guard, similarity - guard
                # The full mean still bounds the minimum from above. Its
                # lower bound could wrongly prune an independent competitor.
                if not bursts[left].keys().isdisjoint(bursts[right].keys()):
                    lower = -math.inf
            if upper < floor:
                continue
            contenders.append((left, right, upper))
            floor = max(floor, lower)
        best = None
        for left, right, upper in contenders:
            check()
            if upper < floor:
                continue
            if (left, right) not in exact:
                if uniform[left] and uniform[right]:
                    dot = score(left.clear[0], right.clear[0])
                    sizes = uniform[left], uniform[right]
                    comparisons = _comparisons(bursts[left], bursts[right], check, sizes)
                    values = (_uniform_linkage(a, b, dot, check) for a, b in comparisons)
                else:
                    comparisons = _comparisons(bursts[left], bursts[right], check)
                    values = (_linkage(a, b, score, check) for a, b in comparisons)
                exact[left, right] = min(values, default=-math.inf)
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
        means[left] = _mean(bursts[left], vectors, weights, check)
        updated = set()
        for a, b in edges:
            check()
            if a in (left, right) or b in (left, right):
                exact.pop((a, b), None)
                other = b if a in (left, right) else a
                # Only compatible edges may contribute to the priority
                # bound. New conflicts are permanent under contraction.
                if not left.conflict(other):
                    updated.add(_edge(left, other))
            else:
                updated.add((a, b))
        edges = updated
    return means.keys()
