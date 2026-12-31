"""Sparse nominations and whole-union average linkage for explicit rebuilds."""

import heapq
import math
from collections import Counter, OrderedDict
from fractions import Fraction
from itertools import chain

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


class _BatchTokens:
    """Intern multisets of numerically interchangeable inputs for one discovery.

    Components grow only by disjoint unions. A member and batch size
    identify unchanged inputs, even when a core absorbs other events.
    Different observations can share a numerical token without sharing
    event identity, exclusions or nominations.
    """

    def __init__(self, contributing, check):
        self.inputs = contributing
        self.check = check
        self.batches = {}
        self.shapes = {}
        self.probes = {}
        self.aliases = {}
        self.covered = set()

    def _split(self, groups, probes, score):
        """Split by rounded dots, including diagonals and singleton probes."""
        unresolved = [group for group in groups if len(group) > 1]
        for probe in probes:
            if not unresolved:
                break
            remaining = []
            for group in unresolved:
                split = {}
                for key in group:
                    self.check()
                    split.setdefault(score(key, probe), []).append(key)
                remaining.extend(part for part in split.values() if len(part) > 1)
            unresolved = remaining
        return unresolved

    def refine(self, score, active=None):
        """Extend the proof without storing or revisiting the old score matrix.

        Old classes need only new columns. New rows must agree against every
        column, including retired contenders. Keep cohorts separate except
        for identical inputs. Each ordered pair is probed at most once.
        Return whether the raw sums must switch from vectors to probe IDs.
        """
        new = []
        for key in self.inputs if active is None else active:
            self.check()
            if key in self.covered:
                continue
            self.covered.add(key)
            vector = self.inputs[key]
            if vector not in self.probes:
                self.probes[vector] = key
                new.append(key)
        if not new:
            return False

        old = {}
        for key, alias in self.aliases.items():
            self.check()
            old.setdefault(alias, []).append(key)
        groups = self._split(old.values(), new, score)
        groups.extend(self._split([new], self.probes.values(), score))
        aliases = {key: key for key in self.probes.values()}
        for group in groups:
            for key in group:
                self.check()
                aliases[key] = group[0]
        moved = set()
        for key, alias in self.aliases.items():
            self.check()
            if aliases[key] != alias:
                moved.add(key)
        self.aliases = aliases
        if not old:
            self.batches.clear()
            self.shapes.clear()
            return True
        # A representative stays first in its own subclass. A newly split
        # subclass gets a previously unused ID. Old numerical shapes and
        # their sums therefore stay valid, but a batch containing any moved
        # probe (including a duplicate vector) must resolve its shape again.
        if moved:
            for identity, (_, _, probes) in tuple(self.batches.items()):
                self.check()
                if not moved.isdisjoint(probes):
                    del self.batches[identity]
        return False

    def token(self, batch):
        identity = batch[0], len(batch)
        if identity not in self.batches:
            counts = Counter()
            probes = []
            for key in batch:
                self.check()
                vector = self.inputs[key]
                if self.aliases:
                    probe = self.probes[vector]
                    probes.append(probe)
                    counts[self.aliases[probe]] += 1
                else:
                    counts[vector] += 1
            shape = frozenset(counts.items())
            # Raw sums may outlive this shape. Never recycle their tokens.
            self.batches[identity] = shape, self.shapes.setdefault(shape, object()), probes
        return self.batches[identity][1]

    def retain(self, events_by_core):
        """Preserve token identity for live batches and pending reductions."""
        batches, shapes = {}, {}
        for events in events_by_core:
            for batch in events.values():
                self.check()
                identity = batch[0], len(batch)
                if identity in self.batches:
                    shape, token, _ = batches[identity] = self.batches[identity]
                    shapes[shape] = token
        self.batches, self.shapes = batches, shapes

    def pair(self, first, second):
        return frozenset((self.token(first), self.token(second)))


class _Extensions:
    """Extend evaluated reductions only when they contend again after a join.

    An unordered key denotes the full sum. An ordered key drops shared
    events from the first endpoint only. Keep each growing core's latest
    input batches, shared by every affected edge, and a bounded set of exact
    dot sums for growing burst pairs. A miss rescans just that pair.
    """

    def __init__(self, contributing, score, check):
        # Allow both generations of one growing burst against all rivals.
        self.limit = 2 * len(contributing)
        self.score = score
        self.check = check
        self.contributing = contributing
        self.batches = _BatchTokens(contributing, check)
        self.raw = OrderedDict()
        self.pending = {}
        self.evicted = False

    def prepare_round(self, contenders, floor):
        """Prove interchangeability only for observations that can compete.

        Pending sums and exact totals refer to actual observations and
        remain valid even if a later column splits a numerical class.
        """
        if not self.evicted:
            return
        if len(self.batches.covered) == len(self.contributing):
            return
        # Visit each core once even when many contenders share an endpoint.
        cores = set()
        for left, right, upper in contenders:
            self.check()
            if upper >= floor:
                cores.update((left, right))
        active = (key for core in cores for key in core.clear)
        if self.batches.refine(self.score, active):
            self.raw.clear()

    def begin_join(self, left, right, bursts):
        """Invalidate only reductions whose endpoints are about to change."""
        predecessors = {}
        for key in tuple(self.pending):
            self.check()
            if left in key or right in key:
                del self.pending[key]
            else:
                _, _, old, added, growing, _ = self.pending[key]
                # Either ordering partitions the same live core. Scan its
                # two input maps once, so all predecessors together cost O(N).
                predecessors[growing] = old, added
        self.batches.retain(chain(bursts.values(), chain.from_iterable(predecessors.values())))
        self.sizes = {left: len(left.clear), right: len(right.clear)}

    def offer(self, merged, other, old, added, bursts, totals, disjoint):
        """Prefer the larger predecessor if both nominated the same rival."""
        full = totals.get(frozenset((old, other)))
        for key, value in (
            (frozenset((merged, other)), full),
            ((merged, other), full if disjoint else totals.get((old, other))),
            ((other, merged), full if disjoint else totals.get((other, old))),
        ):
            if value is None:
                continue
            previous = self.pending.get(key)
            if previous is None or self.sizes[added] < previous[0]:
                self.pending[key] = self.sizes[added], value, bursts[old], bursts[added], merged, other

    def _sum(self, first, second):
        key = self.batches.pair(first, second)
        if key in self.raw:
            self.raw.move_to_end(key)
            return self.raw[key]
        total = Fraction()
        for a in first:
            for b in second:
                self.check()
                total += Fraction(self.score(a, b))
        return total

    def extend(self, key, bursts):
        if key not in self.pending:
            return None
        _, total, old, added, growing, other = self.pending[key]
        opposite = bursts[other]
        drop = None if isinstance(key, frozenset) else key[0]
        for event, extra in added.items():
            self.check()
            if drop is growing and event in opposite:
                continue
            if drop is other and event in opposite and event not in old:
                # The opposite event was private. Its entire former
                # column has left the reduction, so rebuild this direction.
                return None
            batch = bursts[growing][event]
            for label, rival in opposite.items():
                self.check()
                if drop is other and label in bursts[growing]:
                    continue
                if event not in old:
                    total += Fraction(_pair_mean(extra, rival, self.score, self.check))
                    continue
                prior = old[event]
                before = self._sum(prior, rival)
                after = before + self._sum(extra, rival)
                pair = self.batches.pair(batch, rival)
                self.raw[pair] = after
                self.raw.move_to_end(pair)
                if len(self.raw) > self.limit:
                    self.raw.popitem(last=False)
                    self.evicted = True
                # Both the direct sum and the outer sum round *before*
                # division. Neither mean recovers its unrounded numerator.
                total -= Fraction(float(before) / (len(prior) * len(rival)))
                total += Fraction(float(after) / (len(batch) * len(rival)))
        return total


def _direct_minimum(edge, estimates, guard, score, check, keys, reuse, totals, extensions):
    """Only omit a reduction when it cannot lower the direct minimum."""
    if reuse and reuse.margins:
        return reuse.minimum(edge, totals)
    batches = tuple(keys.bursts[core] for core in edge)
    minimum = math.inf
    for estimate, side in estimates:
        if estimate - guard > minimum:
            break
        direction = frozenset(edge) if side == _FULL else (edge[side], edge[1 - side])
        total = totals.get(direction)
        if total is None:
            total = extensions.extend(direction, keys.bursts)
        if total is not None:
            count = len(batches[0]) * len(batches[1])
            if side != _FULL:
                count -= len(_shared(*batches, check)) * len(batches[1 - side])
            totals[direction] = total
            minimum = min(minimum, float(total) / count)
            continue
        if side == _FULL:
            first, second = batches[0].values(), batches[1].values()
        else:
            other = batches[1 - side]
            first, second = [], other.values()
            for event, batch in batches[side].items():
                check()
                if event not in other:
                    first.append(batch)
        if reuse and reuse.expand(first, second, score, check):
            return reuse.minimum(edge, totals)
        total = totals[direction] = _linkage_sum(first, second, score, check)
        value = float(total) / (len(first) * len(second))
        minimum = min(minimum, value)
    return minimum


def _uniform_linkage(left, right, dot, check):
    """Sum rounded burst-pair means exactly, retaining one-event deductions."""
    numerator, denominator = dot.as_integer_ratio()

    def mean(a, b):
        pairs = a * b
        # Reproduce the inner fsum rounding before division.
        return (numerator * pairs / denominator) / pairs

    return _margins(left, right, mean, check)


def _margins(left, right, pair_mean, check):
    """Keep exact sums of rounded means per event shape until outer rounding."""
    total = Fraction()
    rows, columns = Counter(), Counter()
    for a, first_count in left.items():
        for b, second_count in right.items():
            check()
            mean = Fraction(pair_mean(a, b))
            rows[a] += mean * second_count
            columns[b] += mean * first_count
            total += mean * (first_count * second_count)
    return total, (rows, columns)


def _minimum(left, right, total, deductions, check, token, edge, totals):
    """Subtract shared events from just one side per supported orientation."""
    totals[frozenset(edge)] = total
    minimum = float(total) / (len(left) * len(right))
    shared = _shared(left, right, check)
    if shared:
        for own, other, costs, direction in (
            (left, right, deductions[0], edge), (right, left, deductions[1], edge[::-1]),
        ):
            count = len(own) - len(shared)
            if count:
                subtotal = total
                for event in shared:
                    check()
                    subtotal -= costs[token(own[event])]
                value = float(subtotal) / (count * len(other))
                totals[direction] = subtotal
                minimum = min(minimum, value)
    return minimum


def _score_uniform(contenders, floor, uniform, bursts, score, exact, totals, check):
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
            exact[left, right] = _minimum(
                bursts[left], bursts[right], total, costs, check, len, (left, right), totals,
            )


class _ReductionKeys:
    """Identify equivalent numerical reductions within one round.

    Both fsum levels are insensitive to permutation. Preserve multiplicity
    within and across events, including the divisors at both levels. Intern
    each live core once so edge keys never rescan a growing common endpoint.
    """

    def __init__(self, bursts, batches, check):
        self.bursts = bursts
        self.batches = batches
        self.check = check
        self.events = {}
        self.shapes = {}
        self.tokens = {}

    def token(self, core):
        """Intern a full histogram independently of which events overlap."""
        if core not in self.tokens:
            events = self.events[core] = {}
            for event, batch in self.bursts[core].items():
                self.check()
                events[event] = self.batches.token(batch)
            shape = frozenset(Counter(events.values()).items())
            self.tokens[core] = self.shapes.setdefault(shape, len(self.shapes))
        return self.tokens[core]

    def _endpoint(self, core, shared):
        dropped = Counter()
        for event in shared:
            self.check()
            dropped[self.events[core][event]] += 1
        return self.tokens[core], frozenset(dropped.items())

    def endpoints(self, left, right, estimates):
        """Each orientation drops events on one side against the full other.

        Their pairing across sides is irrelevant. Symmetric dots allow
        swapping the two complete endpoints, including their deductions.
        """
        # Only disjoint edges have just the full comparison.
        shared = ()
        if len(estimates) > 1:
            shared = _shared(self.bursts[left], self.bursts[right], self.check)
        return self._endpoint(left, shared), self._endpoint(right, shared)


class _SharedLinkage:
    """Amortize direct reductions for one unordered pair of full shapes.

    Small independent subsets may prune the full comparison entirely.
    Build margins only once the requested dots would pay for a full pass.
    """

    def __init__(self, left, right, keys):
        self.keys = keys
        self.cores = left, right
        self.remaining = len(left.clear) * len(right.clear)
        self.margins = None

    def expand(self, first, second, score, check):
        """Charge only surviving comparisons, skipping cached reductions."""
        self.remaining -= sum(map(len, first)) * sum(map(len, second))
        if self.remaining > 0:
            return False

        samples, counts = [], []
        for core in self.cores:
            events = self.keys.events[core]
            counts.append(Counter(events.values()))
            batches = {}
            for event, token in events.items():
                check()
                batches[token] = self.keys.bursts[core][event]
            samples.append(batches)

        def mean(a, b):
            return _pair_mean(samples[0][a], samples[1][b], score, check)

        self.margins = _margins(*counts, mean, check)
        return True

    def minimum(self, edge, totals):
        """Align deductions with the stored endpoint order, even after ID swaps."""
        left, right = edge
        if self.keys.tokens[left] != self.keys.tokens[self.cores[0]]:
            left, right = right, left
        return _minimum(self.keys.events[left], self.keys.events[right], *self.margins,
                        self.keys.check, lambda value: value, (left, right), totals)


def _score_buckets(contenders, floor, bounds, exact, keys, check):
    """Share margins across full shapes and overlap keys per common endpoint.

    Within an overlap bucket each shared set fits in its distinct opposite
    core, so all deductions together fit in linear space. Disjoint keys
    have fixed size and need only the ordinary direct result cache.
    """
    buckets = {}
    for left, right, upper in contenders:
        check()
        if upper < floor:
            continue
        shape = common = None
        if (left, right) not in exact:
            shape = tuple(sorted((keys.token(left), keys.token(right))))
            if len(bounds[left, right]) > 1:
                common = left if len(left.clear) >= len(right.clear) else right
        buckets.setdefault(shape, {}).setdefault(common, []).append((left, right, upper))
    for groups in buckets.values():
        check()
        reuse = None
        first = next(iter(groups.values()))
        if len(groups) > 1 or (None not in groups and len(first) > 1):
            left, right, _ = first[0]
            reuse = _SharedLinkage(left, right, keys)
        for edges in groups.values():
            yield edges, reuse


def _pair_mean(first, second, score, check):
    """Round the sum of direct dots before dividing by the observation count."""
    def pairs():
        for a in first:
            for b in second:
                check()
                yield score(a, b)

    return math.fsum(pairs()) / (len(first) * len(second))


def _linkage_sum(left, right, score, check):
    """Keep the exact outer sum of rounded pair means, including nonedges."""
    return sum((
        Fraction(_pair_mean(first, second, score, check)) for first in left for second in right
    ), Fraction())


def _excluded(added, other, check):
    """All added events must disappear when dropping events shared with other.

    Check the size first so each predecessor scans at most the opposite
    core's events, at most twice the live event count across a join.
    """
    if len(added) > len(other):
        return False
    for event in added:
        check()
        if event not in other:
            return False
    return True


def discover(cores, representatives, rows, vectors, weights, score, cutoff, check):
    """Greedily join compatible adjacent cores by descending inclusive mean.

    The nomination graph contracts after each merge. With N observations of
    total dimension D, at most 2N edges are live. Scan those edges at most
    O(N) times and rebuild only merged means. Each contender has at most
    three orientations. Ordinary work is O(N²D),
    space O(ND) plus constraints. New bounds scan the smaller event
    set per edge, at most N events across a merged core's neighbors.
    Contenders share identical reductions within each round's buckets.
    Extend evaluated sums across one join, retaining up to 2N exact raw
    sums per request. Recompute missing burst pairs directly, or the
    orientation if no suitable predecessor survives. Near ties or overlaps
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
    totals = {}
    extensions = _Extensions(contributing, score, check)
    uniform = {}
    for core in cores:
        check()
        identical = all(
            contributing[key] == contributing[core.clear[0]] for key in core.clear
        )
        uniform[core] = Counter(map(len, bursts[core].values())) if identical else None
    history = []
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
        extensions.prepare_round(contenders, floor)
        _score_uniform(contenders, floor, uniform, bursts, score, exact, totals, check)
        keys = _ReductionKeys(bursts, extensions.batches, check)
        best = None
        for bucket, reuse in _score_buckets(contenders, floor, bounds, exact, keys, check):
            scores = {}
            for left, right, upper in bucket:
                check()
                if upper < floor:
                    continue
                if (left, right) not in exact:
                    estimates = bounds[left, right]
                    endpoints = keys.endpoints(left, right, estimates)
                    key = frozenset(endpoints)
                    edge = left, right
                    directions = ((endpoints[0], edge), (endpoints[1], edge[::-1]),
                                  (None, frozenset(edge)))
                    if key not in scores:
                        value = _direct_minimum(
                            edge, estimates, guard, score, check, keys, reuse, totals, extensions,
                        )
                        # Equivalent edges can reverse order. Match both
                        # the full shape and the removed events' shapes.
                        scores[key] = value, {
                            endpoint: totals[direction]
                            for endpoint, direction in directions
                            if direction in totals
                        }
                    value, reductions = scores[key]
                    for endpoint, direction in directions:
                        if endpoint in reductions:
                            totals[direction] = reductions[endpoint]
                    exact[edge] = value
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
        extensions.begin_join(left, right, bursts)
        history.append(Evidence(
            first=left.clear[0], second=right.clear[0], score=-best[0], kind="linkage",
        ))
        left.absorb(right)
        del means[right]
        updated = set()
        retained = {}
        for a, b in edges:
            check()
            if a in (left, right) or b in (left, right):
                exact.pop((a, b), None)
                estimates = bounds.pop((a, b), ())
                old, other = (a, b) if a in (left, right) else (b, a)
                # Only compatible edges may contribute to the priority
                # bound. New conflicts are permanent under contraction.
                if not left.conflict(other):
                    updated.add(_edge(left, other))
                    # A disjoint edge's sole comparison serves either
                    # direction. An overlapping minimum never does.
                    added = right if old is left else left
                    disjoint = len(estimates) == 1
                    extensions.offer(left, other, old, added, bursts, totals, disjoint)
                    value = totals.get(frozenset((old, other)) if disjoint else (old, other))
                    if value is not None and _excluded(bursts[added], bursts[other], check):
                        retained[left, other] = value
            else:
                updated.add((a, b))
                for direction in ((a, b), (b, a), frozenset((a, b))):
                    if direction in totals:
                        retained[direction] = totals[direction]
        edges = updated
        totals = retained
        del bursts[right]
        bursts[left] = _bursts(left.clear, rows, check)
        uniform[left] = Counter(map(len, bursts[left].values())) if identical else None
        means[left] = _Means(bursts[left], vectors, weights, check)
    # Independent branches can interleave before they join. Filter the
    # chronological history by final membership without retaining retired cores.
    survivors = {}
    for core in means:
        for key in core.clear:
            check()
            survivors[key] = core
    for item in history:
        check()
        survivors[item.first].scores.append(item)
    return means.keys()
