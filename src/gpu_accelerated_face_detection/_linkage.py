"""Sparse nominations and whole-union average linkage for explicit rebuilds."""

import heapq
import math

from ._ranking import _dot
from .gallery import Evidence


def _nominate(representatives, rows, score, check):
    """Nominate mutual top-two or directed top-two with a shared neighbor.

    Each core gets at most two votes, ordered by best real representative
    score then observation ID. Repeated frames cannot occupy both slots.
    Select candidates separately for each source so two people at the same
    event can each nominate the appropriate person in another event.
    """
    nearest = {}
    for source, examples in representatives.items():
        best = {}
        for target, others in representatives.items():
            check()
            if source == target or source.conflict(target):
                continue
            choice = None
            for first in examples:
                for second in others:
                    check()
                    event = rows[second].burst
                    if event and event == rows[first].burst:
                        continue
                    candidate = (-score(first, second), second, first)
                    if choice is None or candidate < choice:
                        choice = candidate
            if choice is not None:
                key = choice[1]
                bucket = (rows[key].burst, None if rows[key].burst else rows[key].photo)
                if bucket not in best or choice < best[bucket][0]:
                    best[bucket] = choice, target
        nearest[source] = {target for _, target in heapq.nsmallest(2, best.values())}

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
    return bursts.values()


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
        for batch in bursts:
            check()
            means.append(tuple(
                math.fsum(values) / len(batch)
                for values in zip(*(vectors[key][branch] for key in batch))
            ))
        result[branch] = tuple(math.fsum(values) / len(means) for values in zip(*means))
    return result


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
    cross pair directly once. Ordinary work is O(N²D), space O(ND) plus
    constraints. Repeatedly indistinguishable competitors can add direct
    comparisons when a core changes. Cache only live contenders. Exact
    scores decide both membership and priority, with ID breaking ties.
    """
    edges = _nominate(representatives, rows, score, check)
    bursts = {core: _bursts(core.clear, rows, check) for core in cores}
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
        uniform[core] = len(core.clear) == len(bursts[core]) and all(
            vectors[key] == vectors[core.clear[0]] for key in core.clear
        )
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
                    # Identical stored vectors from distinct events can
                    # produce a star of tied edges. Sum the repeated dot
                    # by multiplication, preserving both rounding steps.
                    count = len(left.clear) * len(right.clear)
                    value = score(left.clear[0], right.clear[0]) * count / count
                else:
                    value = _linkage(bursts[left], bursts[right], score, check)
                exact[left, right] = value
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
            and vectors[left.clear[0]] == vectors[right.clear[0]]
        )
        left.absorb(right, [Evidence(
            first=left.clear[0], second=right.clear[0], score=-best[0], kind="linkage",
        )])
        del means[right]
        del bursts[right]
        bursts[left] = _bursts(left.clear, rows, check)
        uniform[left] = identical and len(left.clear) == len(bursts[left])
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
