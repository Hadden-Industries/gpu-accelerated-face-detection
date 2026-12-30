"""Native window traversal and cross-pass association in upright coordinates."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import groupby
import math

import networkx as nx
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

from ._session import _SolverLimit
from .analysis import ReferenceSettings


@dataclass(frozen=True, slots=True)
class Detection:
    """Keep projected proposals exact through association and weighted fusion."""

    box: tuple[Fraction, Fraction, Fraction, Fraction]
    landmarks: tuple[tuple[Fraction, Fraction], ...] | None
    score: float
    source: int
    # Upright rounding intervals for detector x, y, width and height.
    intervals: tuple[tuple[Fraction, Fraction], ...] = ()


def origins(length: int) -> Iterator[int]:
    """Shift the last native window flush with the border exactly once."""
    last = max(0, length - 1280)
    yield from range(0, last, 1024)
    yield last


def _compatible(a: Detection, b: Detection, minimum_iou: Fraction, point_tolerance: Fraction) -> bool:
    """Require matching geometry across different views, never identity scores."""
    if a.source == b.source:
        return False
    if a.landmarks is None or b.landmarks is None:
        # Without keypoints, only coincident boxes identify the same region.
        # Adjacent FP32 values at the same scale touch at a rounding
        # midpoint. Require overlapping interiors, not just that boundary.
        if not a.intervals or not b.intervals:
            return False
        return all(
            lo < other_hi and other_lo < hi
            for (lo, hi), (other_lo, other_hi) in zip(a.intervals, b.intervals)
        )
    x, y, r, d = a.box
    u, v, s, t = b.box
    area = max(0, min(r, s)-max(x, u)) * max(0, min(d, t)-max(y, v))
    union = (r-x)*(d-y) + (s-u)*(t-v) - area
    if area < minimum_iou * union:
        return False
    limit_squared = (point_tolerance * min(r-x, d-y, s-u, t-v))**2
    return all((px-qx)**2 + (py-qy)**2 <= limit_squared
               for (px, py), (qx, qy) in zip(a.landmarks, b.landmarks))


def _merge(group: list[Detection], weighted: bool) -> Detection:
    """Prefer usable geometry. Fuse only complete, corresponding points."""
    usable = [face for face in group if face.landmarks is not None]
    best = max(usable or group, key=lambda face: face.score)
    if not weighted or len(usable) < 2 or not best.score:
        return best
    weights = [Fraction(face.score) for face in usable]
    total = sum(weights)

    def average(values):
        return sum(weight * v for weight, v in zip(weights, values)) / total

    box = tuple(map(average, zip(*(face.box for face in usable))))
    points = tuple(tuple(map(average, zip(*column)))
                   for column in zip(*(face.landmarks for face in usable)))
    return Detection(box, points, best.score, best.source)


def _distance(a: Detection, b: Detection) -> float:
    """Round the sum of all measured corner and landmark distances once."""
    def displacement(p, q):
        # Convert only the displacement to solver precision. Rounding absolute
        # positions first can change a tie when both faces move together.
        return math.hypot(p[0]-q[0], p[1]-q[1])

    # Rounded subtotals can turn a strict preference into a tie before solving.
    terms = [displacement(a.box[:2], b.box[:2]), displacement(a.box[2:], b.box[2:])]
    if a.landmarks is not None and b.landmarks is not None:
        terms.extend(displacement(p, q) for p, q in zip(a.landmarks, b.landmarks))
    return math.fsum(terms)


class _ActiveIntervals:
    """Index live y intervals by exact top and canonical proposal index."""

    def __init__(self, regions):
        self.order = sorted((box[1], i) for i, box in regions.items())
        self.base = 1 << (len(regions)-1).bit_length()
        self.nodes = [()] * (2*self.base)
        self.leaves = {index: node for node, (_, index) in enumerate(self.order, self.base)}

    def update(self, index, endpoint=None):
        """Insert a (bottom, source) endpoint or remove an expired interval."""
        node = self.leaves[index]
        self.nodes[node] = () if endpoint is None else (endpoint,)
        while node > 1:
            node //= 2
            children = self.nodes[2*node] + self.nodes[2*node+1]
            # A query excludes exactly one source. The two highest bottoms
            # from distinct sources therefore suffice, including at ties.
            best = ()
            for record in sorted(children, reverse=True):
                if not best:
                    best = (record,)
                elif record[1] != best[0][1]:
                    best += (record,)
                    break
            self.nodes[node] = best

    def overlapping(self, top, bottom, source):
        """Yield other sources whose live intervals overlap the open query."""
        stop = bisect_left(self.order, (bottom,))
        pending = [(1, 0, self.base)]
        while pending:
            node, start, end = pending.pop()
            if start >= stop:
                continue
            if not any(peer != source and high > top for high, peer in self.nodes[node]):
                continue
            if node >= self.base:
                yield self.order[start][1]
            else:
                middle = (start+end)//2
                pending.append((2*node+1, middle, end))
                pending.append((2*node, start, middle))


def _overlapping_pairs(faces, regions, check, *, required):
    """Yield cross-pass overlaps with at least one member of the required subset."""
    if not required:
        return
    # Subsets preserve canonical source order.
    first, last = next(iter(regions)), next(reversed(regions))
    if faces[first].source == faces[last].source:
        return
    # Expire each region once. Outside the boundary path of the y prefix,
    # every subtree we descend contains a cross-pass overlap. This uses
    # linear index space and O((n + overlaps) log n) sweep work.
    expiry = []
    active = _ActiveIntervals(required)
    # In the cell sweep complete rows can only pair with incomplete rows.
    # Keep them out of each other's queries even when all cells coincide.
    pools = (active,)
    if len(required) < len(regions):
        others = {i: box for i, box in regions.items() if i not in required}
        pools += (_ActiveIntervals(others),)

    for index in sorted(regions, key=lambda i: regions[i][0]):
        check()
        left, top, right, bottom = regions[index]
        while expiry and expiry[0][0] <= left:
            check()
            _, expired, owner = heappop(expiry)
            owner.update(expired)
        source = faces[index].source
        target = active if index in required else pools[1]
        queries = pools if target is active else (active,)
        for peers in queries:
            for other in peers.overlapping(top, bottom, source):
                check()
                yield index, other
        target.update(index, (bottom, source))
        heappush(expiry, (right, index, target))


def _candidates(faces, check):
    """Search nominal boxes for positive IoU and independent cells for missing points."""
    boxes = {}
    needs_cells = False
    for i, face in enumerate(faces):
        check()
        if face.landmarks is not None:
            boxes[i] = face.box
        elif face.intervals:
            needs_cells = True
    yield from _overlapping_pairs(faces, boxes, check, required=boxes)
    if needs_cells:
        positions = {}
        incomplete = {}
        for i, face in enumerate(faces):
            check()
            if face.intervals:
                (x0, x1), (y0, y1) = face.intervals[:2]
                positions[i] = (x0, y0, x1, y1)
                if face.landmarks is None:
                    incomplete[i] = positions[i]
        yield from _overlapping_pairs(faces, positions, check, required=incomplete)


def _prior_matches(faces, settings, check):
    """Index compatible edges by the later pass's proposal."""
    # Profile limits are declared decimals. Detector measurements are binary.
    minimum_iou = Fraction(str(settings.minimum_iou))
    point_tolerance = Fraction(str(settings.point_tolerance))
    matches = [{} for _ in faces]
    for index, other in _candidates(faces, check):
        if _compatible(faces[index], faces[other], minimum_iou, point_tolerance):
            earlier, later = sorted((index, other))
            matches[later][earlier] = _distance(faces[index], faces[other])
    return matches


def _assign_pass(indices, groups, matches, check):
    """Maximise one-to-one matches, then minimise total mean group displacement."""
    # Earlier anchors and current proposals occupy disjoint ranges of the
    # canonical face order. Only complete-link edges enter the graph.
    graph = nx.Graph(backend="networkx")
    for index in indices:
        check()
        neighbours = matches[index]
        for anchor in sorted(neighbours):
            check()
            group = groups.get(anchor)
            if group is None or not all(member in neighbours for member in group):
                continue
            # Preserve the measured binary64 distances even when the mean
            # would round two strictly different costs to the same float.
            total = sum(Fraction(neighbours[member]) for member in group)
            graph.add_edge(anchor, index, cost=total / len(group))

    assignment = {}
    check()
    for part in nx.connected_components(graph, backend="networkx"):
        check()
        # A single edge or star can supply exactly one pair. Neighbours
        # were inserted in canonical order, including for a true tie.
        centre = next((node for node in part if graph.degree[node] == len(part)-1), None)
        if centre is not None:
            best = None
            for other, data in graph[centre].items():
                check()
                if best is None or data["cost"] < best:
                    best, peer = data["cost"], other
            assignment[max(centre, peer)] = min(centre, peer)
            continue

        # A common denominator per component gives the solver integer-only
        # arithmetic. Cardinality is a separate objective, so even zero-cost
        # edges and unmatched proposals require no offset or penalty.
        denominator = 1
        edges = graph.edges(sorted(part), data="cost")
        for _, _, cost in edges:
            check()
            denominator = math.lcm(denominator, cost.denominator)
        component = nx.Graph(backend="networkx")
        for anchor, index, cost in edges:
            check()
            weight = -cost.numerator * (denominator // cost.denominator)
            component.add_edge(anchor, index, weight=weight)
        check()
        pairs = nx.max_weight_matching(component, maxcardinality=True, backend="networkx")
        check()
        for u, v in pairs:
            check()
            assignment[max(u, v)] = min(u, v)
    check()
    return assignment


def _components(matches, check):
    """Split the sparse compatibility graph before considering any reassignment."""
    columns, offsets = [], [0]
    for neighbours in matches:
        check()
        columns.extend(neighbours)
        offsets.append(len(columns))
    graph = csr_array(([1] * len(columns), columns, offsets), shape=(len(matches), len(matches)))
    check()
    _, labels = connected_components(graph, directed=False)
    parts = defaultdict(list)
    for index, label in enumerate(labels):
        check()
        parts[label].append(index)
    return parts.values()


def _certified_by_pair(part, source_ids, matches, counts, incumbent, check):
    """Two passes need at least their combined size minus a maximum matching."""
    largest = max(counts.values())
    if 2*largest < incumbent:
        return False

    # Each compatible edge belongs to one pair. Ignore pairs too small
    # to certify even if they have no edges.
    edges = defaultdict(list)
    for member in part:
        check()
        source = source_ids[member]
        if counts[source] + largest < incumbent:
            continue
        for earlier in matches[member]:
            check()
            prior = source_ids[earlier]
            if counts[source] + counts[prior] >= incumbent:
                edges[prior, source].append((earlier, member))

    # Descending sizes let us stop each scan at the first ineligible
    # pair. Every pair visited before a certificate has at least one edge.
    eligible = (s for s in counts if counts[s] + largest >= incumbent)
    sources = sorted(eligible, key=counts.get, reverse=True)
    for i, source in enumerate(sources):
        check()
        for j in range(i+1, len(sources)):
            check()
            other = sources[j]
            slack = counts[source] + counts[other] - incumbent
            if slack < 0:
                break
            a, b = sorted((source, other))
            pairs = edges.pop((a, b), ())
            if len(pairs) <= slack:
                return True
            if not slack:
                continue  # Any edge rules out this certificate.
            # Omit isolated vertices so one large pass touching many
            # small passes costs space and setup only for actual edges.
            left, right = {}, {}
            rows, columns = [], []
            for u, v in pairs:
                check()
                rows.append(left.setdefault(u, len(left)))
                columns.append(right.setdefault(v, len(right)))
            graph = csr_array(([1] * len(pairs), (rows, columns)), shape=(len(left), len(right)))
            check()
            partners = maximum_bipartite_matching(graph, perm_type="column")
            check()
            if (partners >= 0).sum() <= slack:
                return True
    return False


def _cost_digits(weights, selected, limits, constraint, check):
    """Append sparse base-256 addition equations, returning low-to-high digit columns."""
    digits = []
    carry = None
    bound = selected * max(weights.values())
    while bound:
        check()
        shift = 8 * len(digits)
        digit = len(limits)
        digits.append(digit)
        limits.append(255)
        terms = [(digit, -1)]
        for column, weight in weights.items():
            check()
            coefficient = (weight >> shift) & 255
            if coefficient:
                terms.append((column, coefficient))
        if carry is not None:
            terms.append((carry, 1))
        bound >>= 8
        if bound:
            # At most one carry unit per selected edge. The remaining
            # high digits of the total bound can be tighter still.
            carry = len(limits)
            limits.append(min(selected, bound))
            terms.append((carry, -256))
        constraint(terms, 0, 0)
    return digits


def _joint_groups(indices, source_ids, matches, incumbent, check):
    """Minimise complete-link groups in one unresolved multi-pass component.

    A binary variable assigns a member to itself or an earlier compatible
    anchor. Only a strict count improvement replaces the canonical grouping.
    Among improvements of minimum count, minimise total anchor displacement.
    """
    distances, pairs = {}, []
    candidates = {i: defaultdict(list) for i in indices}
    diagonal = {}
    values, columns, offsets = [], [], [0]
    lower, upper = [], []

    def constraint(terms, lo, hi):
        """Append one sparse row without allocating a dense constraint matrix."""
        for column, coefficient in terms:
            columns.append(column)
            values.append(coefficient)
        offsets.append(len(values))
        lower.append(lo)
        upper.append(hi)

    for member in indices:
        check()
        diagonal[member] = len(pairs)
        pairs.append((member, member))
        for anchor in sorted(matches[member]):
            check()
            candidates[anchor][source_ids[member]].append(len(pairs))
            distances[len(pairs)] = Fraction(matches[member][anchor])
            pairs.append((anchor, member))
        constraint(((j, 1) for j in range(diagonal[member], len(pairs))), 1, 1)

    for anchor, sources in candidates.items():
        check()
        # Every represented pass needs an open anchor and has one slot.
        for slots in sources.values():
            check()
            constraint([(diagonal[anchor], -1), *((j, 1) for j in slots)], -math.inf, 0)

    limits = [1] * len(pairs)
    # One local anchor ordinal per member lets one inequality separate
    # incompatible peers at every anchor, without enumerating triples.
    n = len(indices)
    ordinal = {index: i for i, index in enumerate(indices)}
    labels = {}
    for i, member in enumerate(indices):
        check()
        labels[member] = len(limits)
        limits.append(n-1)
        end = diagonal[indices[i+1]] if i+1 < n else len(pairs)
        terms = [(labels[member], -1)]
        for j in range(diagonal[member], end):
            check()
            anchor = ordinal[pairs[j][0]]
            if anchor:
                terms.append((j, anchor))
        constraint(terms, 0, 0)

    def relaxation(objective):
        """Minimise a sum of integer variables and check the rounded witness exactly."""
        costs = [0] * len(limits)
        for column in objective:
            costs[column] = 1
        try:
            matrix = csr_array((values, columns, offsets), shape=(len(lower), len(limits)))
            check()
            result = milp(costs, integrality=1, bounds=Bounds(0, limits),
                          constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0.})
        except OverflowError:
            raise _SolverLimit from None
        check()
        if result.status == 1:  # SciPy iteration or time limit, possibly with a partial solution.
            raise _SolverLimit
        if result.status != 0 or not result.success:
            raise ValueError
        solution = []
        for value, limit in zip(result.x, limits, strict=True):
            check()
            integer = round(value)
            if abs(value-integer) > 1e-6 or not 0 <= integer <= limit:
                raise ValueError
            solution.append(integer)
        for row, (lo, hi) in enumerate(zip(lower, upper)):
            check()
            total = sum(values[j] * solution[columns[j]] for j in range(offsets[row], offsets[row+1]))
            if not lo <= total <= hi:
                raise ValueError
        if not math.isclose(result.fun, sum(solution[j] for j in objective), rel_tol=0, abs_tol=1e-6):
            raise ValueError
        return solution

    def solve(digit=None):
        """Separate incompatible pairs before accepting a count or fixing a digit."""
        while True:
            solution = relaxation(diagonal.values() if digit is None else [digit])
            if digit is None:
                count = sum(solution[j] for j in diagonal.values())
                if count > incumbent:
                    raise ValueError  # The preliminary grouping is a feasible bound.
                if count == incumbent:
                    return None  # Even this relaxation cannot improve it.

            peers = defaultdict(list)
            for member, label in labels.items():
                check()
                group = peers[solution[label]]
                for earlier in group:
                    check()
                    if earlier not in matches[member]:
                        # Labels lie in [0, n-1]. Exactly one choice of bit
                        # works for distinct labels and neither for equal ones.
                        bit = len(limits)
                        limits.append(1)
                        constraint(((labels[earlier], 1), (label, -1), (bit, n)), 1, n-1)
                group.append(member)
            # Every new row excludes its pair permanently. At most one
            # additional bit and one sparse row per incompatible pair.
            if len(solution) == len(limits):
                return solution

    solution = solve()
    if solution is None:
        return None
    count = sum(solution[j] for j in diagonal.values())

    # Fixed count means exactly n-count non-diagonal edges. Subtract their
    # common minimum and divide out common factors before forming digits.
    selected = len(indices) - count
    minimum = min(distances.values())
    scale = max(cost.denominator for cost in distances.values())  # Binary64 powers of two.
    weights = {}
    divisor = 0
    for column, cost in distances.items():
        check()
        weights[column] = int((cost - minimum) * scale)
        divisor = math.gcd(divisor, weights[column])
    if divisor:
        constraint(((j, 1) for j in diagonal.values()), count, count)
        # Optimise from high to low, fixing each optimum before the next.
        # No float objective has to distinguish adjacent binary64 costs.
        for column in weights:
            check()
            weights[column] //= divisor
        digits = _cost_digits(weights, selected, limits, constraint, check)
        for digit in reversed(digits):
            solution = solve(digit)
            constraint([(digit, 1)], solution[digit], solution[digit])
        encoded = sum(solution[j] << (8*i) for i, j in enumerate(digits))
        actual = sum(cost for j, cost in distances.items() if solution[j])
        if (actual - selected * minimum) * scale != encoded * divisor:
            raise ValueError

    groups = {}
    assigned = set()
    for (anchor, member), value in zip(pairs, solution):
        check()
        if not value:
            continue
        if member in assigned:
            raise ValueError
        if anchor == member:
            groups[anchor] = []
        if anchor not in groups or any(i not in matches[member] for i in groups[anchor]):
            raise ValueError
        groups[anchor].append(member)
        assigned.add(member)
    if len(assigned) != len(indices) or len(groups) != count:
        raise ValueError
    return groups


def _partition(sources, matches, parts, check):
    """Keep the canonical pass assignment when optimal, revising local conflicts."""
    groups = {}
    pass_count = 0
    for _, batch in groupby(range(len(sources)), key=sources.__getitem__):
        pass_count += 1
        indices = list(batch)
        assignment = _assign_pass(indices, groups, matches, check)
        for index in indices:
            check()
            groups.setdefault(assignment.get(index, index), []).append(index)
    if pass_count > 2 and len(groups) > 2:
        for part in parts:
            check()
            counts = Counter(sources[i] for i in part)
            # Two passes already have a maximum matching. For more passes,
            # a group fits one per source. A clique would already have
            # collapsed to one group, so two groups cannot improve either.
            if len(counts) <= 2:
                continue
            anchors = [i for i in part if i in groups]
            if len(anchors) <= max(2, max(counts.values())):
                continue
            # Later proposals point only to earlier neighbours. Walking
            # backwards greedily certifies a set of mutually incompatible
            # proposals, each of which requires its own group.
            blocked = set()
            independent = 0
            for member in reversed(part):
                check()
                if member not in blocked:
                    independent += 1
                    blocked.update(matches[member])
            if len(anchors) <= independent:
                continue
            if _certified_by_pair(part, sources, matches, counts, len(anchors), check):
                continue
            revised = _joint_groups(part, sources, matches, len(anchors), check)
            if revised is not None:
                for anchor in anchors:
                    del groups[anchor]
                groups.update(revised)
    return groups


def _needs_worker(sources, parts, check):
    """Schedule by connected work, never by the total number of proposals."""
    for part in parts:
        check()
        # Provisional scheduling only. Matching grows cubically (dense
        # 32x32 already takes tens of ms in the reference environment).
        # Branch search can grow exponentially even on much smaller graphs.
        # Keep small components and linear two-pass stars off the cold path.
        if len(part) <= 8:
            continue
        counts = Counter(sources[i] for i in part)
        if len(counts) > 2 or (len(part) > 48 and min(counts.values()) > 1):
            return True
    return False


def _groups(faces, settings, check):
    """Release the sparse graph and worker before yielding to the encoder."""
    matches = _prior_matches(faces, settings, check)
    sources = [face.source for face in faces]
    parts = _components(matches, check)
    if _needs_worker(sources, parts, check):
        from ._assignment_worker import solve
        return solve(sources, matches, check)
    return _partition(sources, matches, parts, check)


def associate(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[Detection]:
    """Resolve ties independently of detector row order and fuse in the caller."""
    if not settings.tiles:
        yield from proposals
        return
    faces = sorted(proposals, key=lambda face: (
        face.source, face.box, face.landmarks or (), -face.score, face.intervals,
    ))
    # Source is the primary sort key. A single pass cannot have any edges.
    if not faces or faces[0].source == faces[-1].source:
        for face in faces:
            check()
            yield face
        return
    groups = _groups(faces, settings, check)
    for anchor in sorted(groups):
        check()
        yield _merge([faces[index] for index in groups[anchor]], settings.weighted)
