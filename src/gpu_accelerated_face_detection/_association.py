"""Native window traversal and cross-pass association in upright coordinates."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, groupby, product
import math

from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, min_weight_full_bipartite_matching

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
    """Charge both corner motion and corresponding landmark motion in pixels."""
    def displacement(p, q):
        # Convert only the displacement to solver precision. Rounding absolute
        # positions first can change a tie when both faces move together.
        return math.hypot(p[0]-q[0], p[1]-q[1])

    corners = displacement(a.box[:2], b.box[:2]) + displacement(a.box[2:], b.box[2:])
    if a.landmarks is None or b.landmarks is None:
        return corners
    return corners + math.fsum(displacement(p, q) for p, q in zip(a.landmarks, b.landmarks))


def _prior_matches(faces, settings, check):
    """Sweep once, indexing compatible edges by the later pass's proposal."""
    # Profile limits are declared decimals. Detector measurements are binary.
    minimum_iou = Fraction(str(settings.minimum_iou))
    point_tolerance = Fraction(str(settings.point_tolerance))
    matches = [{} for _ in faces]
    active = []
    for index in sorted(range(len(faces)), key=lambda i: faces[i].box[0]):
        check()
        left, top, _, bottom = faces[index].box
        active = [i for i in active if faces[i].box[2] > left]
        for other in active:
            check()
            if faces[other].box[3] <= top or bottom <= faces[other].box[1]:
                continue
            if _compatible(faces[index], faces[other], minimum_iou, point_tolerance):
                earlier, later = sorted((index, other))
                matches[later][earlier] = _distance(faces[index], faces[other])
        active.append(index)
    return matches


def _assign_pass(indices, groups, matches, check):
    """Maximise one-to-one matches, then minimise total mean group displacement."""
    rows, columns, costs = [], [], []
    # Only anchors of compatible groups need columns. Every other member
    # must also match, so a chain through an ambiguous face cannot join them.
    anchors = {}
    for row, index in enumerate(indices):
        check()
        neighbours = matches[index]
        for anchor in sorted(neighbours):
            check()
            group = groups.get(anchor)
            if group is None or not all(member in neighbours for member in group):
                continue
            rows.append(row)
            columns.append(anchors.setdefault(anchor, len(anchors)))
            costs.append(math.fsum(neighbours[member] for member in group) / len(group))
    if not costs:
        return {}
    # A common scale preserves relative costs. Real edges cost 1..2 (sparse
    # zero means absent). A private unmatched column costs more than every
    # row's real edge combined, so one extra match beats any distance saving.
    count = len(indices)
    scale = max(costs) or 1.
    weights = [1. + cost / scale for cost in costs] + [2.*count + 1.] * count
    rows.extend(range(count))
    columns.extend(range(len(anchors), len(anchors)+count))
    graph = csr_array((weights, (rows, columns)), shape=(count, len(anchors)+count))
    check()
    assigned_rows, assigned_columns = min_weight_full_bipartite_matching(graph)
    check()
    targets = list(anchors)
    return {indices[row]: targets[column] for row, column in zip(assigned_rows, assigned_columns)
            if column < len(targets)}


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


def _joint_groups(indices, faces, matches, check):
    """Minimise complete-link groups in one unresolved multi-pass component.

    A binary variable assigns a member to itself or an earlier compatible
    anchor. Opening one anchor costs more than all possible displacement
    savings, so distance breaks ties only among minimum-count solutions.
    """
    scale = max(max(matches[i].values(), default=0.) for i in indices) or 1.
    costs, pairs = [], []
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
        costs.append(len(indices) + 1.)
        for anchor in sorted(matches[member]):
            check()
            candidates[anchor][faces[member].source].append((member, len(pairs)))
            pairs.append((anchor, member))
            costs.append(matches[member][anchor] / scale)
        constraint(((j, 1) for j in range(diagonal[member], len(pairs))), 1, 1)

    for anchor, sources in candidates.items():
        check()
        # Every represented pass needs an open anchor and has one slot.
        for members in sources.values():
            constraint([(diagonal[anchor], -1), *((j, 1) for _, j in members)], -math.inf, 0)
        # Sources were inserted in pass order, so j's prior edges decide
        # whether these peers can share an anchor.
        for earlier, later in combinations(sources.values(), 2):
            for (i, u), (j, v) in product(earlier, later):
                check()
                if i not in matches[j]:
                    constraint(((u, 1), (v, 1)), -math.inf, 1)

    matrix = csr_array((values, columns, offsets), shape=(len(lower), len(costs)))
    check()
    result = milp(costs, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0.})
    check()
    if not result.success:
        raise ValueError
    groups = {}
    assigned = set()
    for (anchor, member), value in zip(pairs, result.x, strict=True):
        check()
        # Allow numerical residue only at a binary endpoint. Independently
        # verify exact coverage and compatibility before publishing any row.
        if abs(value) <= 1e-6:
            continue
        if not math.isclose(value, 1., abs_tol=1e-6) or member in assigned:
            raise ValueError
        if anchor == member:
            groups[anchor] = []
        if anchor not in groups or any(i not in matches[member] for i in groups[anchor]):
            raise ValueError
        groups[anchor].append(member)
        assigned.add(member)
    if len(assigned) != len(indices):
        raise ValueError
    return groups


def associate(
    proposals: Iterable[Detection], settings: ReferenceSettings, check: Callable[[], None],
) -> Iterator[Detection]:
    """Keep the canonical pass assignment when optimal, revising local conflicts.

    Canonical order resolves ties independently of detector row order. Keep
    proposals and sparse compatibility edges, never images or a dense matrix.
    """
    if not settings.tiles:
        yield from proposals
        return
    faces = sorted(proposals, key=lambda face: (
        face.source, face.box, face.landmarks or (), -face.score, face.intervals,
    ))
    matches = _prior_matches(faces, settings, check)
    groups = {}
    pass_count = 0
    for _, batch in groupby(range(len(faces)), key=lambda index: faces[index].source):
        pass_count += 1
        indices = list(batch)
        assignment = _assign_pass(indices, groups, matches, check)
        for index in indices:
            check()
            groups.setdefault(assignment.get(index, index), []).append(index)
    if pass_count > 2 and len(groups) > 2:
        for part in _components(matches, check):
            check()
            counts = Counter(faces[i].source for i in part)
            # Two passes already have a maximum matching. For more passes,
            # a group fits one per source. A clique would already have
            # collapsed to one group, so two groups cannot improve either.
            if len(counts) <= 2:
                continue
            anchors = [i for i in part if i in groups]
            if len(anchors) <= max(2, max(counts.values())):
                continue
            revised = _joint_groups(part, faces, matches, check)
            if len(revised) > len(anchors):
                raise ValueError  # The preliminary grouping is a feasible bound.
            if len(revised) < len(anchors):
                for anchor in anchors:
                    del groups[anchor]
                groups.update(revised)
    del matches  # Release the graph before yielding to the encoder.
    for anchor in sorted(groups):
        check()
        yield _merge([faces[index] for index in groups[anchor]], settings.weighted)
