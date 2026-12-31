"""Validate scoped owner decisions without converting hints into identity edges."""

from collections.abc import Callable, Iterator, Mapping

from ._profile import _identifier
from .gallery import Constraints, ObservationPair, PersonConstraint


# A person ID and an observation ID may have the same spelling.
type _Node = tuple[bool, str]
type _Edge = tuple[_Node, _Node]


def _edges(
    entries: tuple[ObservationPair | PersonConstraint, ...], person: bool, photos: Mapping[str, str],
    check: Callable[[], None],
) -> Iterator[_Edge]:
    """Reject repeated undirected facts and out-of-scope observation references."""
    if type(entries) is not tuple:
        raise ValueError
    seen = set()
    for entry in entries:
        check()
        if person and type(entry) is PersonConstraint:
            left, right = entry.observation, entry.person
        elif not person and type(entry) is ObservationPair:
            left, right = entry.first, entry.second
        else:
            raise ValueError
        if not _identifier(left) or not _identifier(right):
            raise ValueError
        if left not in photos or (not person and right not in photos):
            raise ValueError
        edge = ((False, left), (person, right))
        endpoints = frozenset(edge)
        if len(endpoints) != 2 or endpoints in seen:
            raise ValueError
        seen.add(endpoints)
        yield edge


class Contradiction(ValueError):
    """Active owner facts conflict even without any inferred assignments."""


def decisions(
    constraints: Constraints, photos: Mapping[str, str], check: Callable[[], None],
) -> tuple[dict[str, _Node], dict[_Node, str], dict[_Node, set[_Node]]]:
    """Close positives only, then lift each negative to its two components.

    The host canonicalizes person aliases and projects off-gallery evidence
    onto in-scope observations. Multiple canonical persons in one component
    would imply a merge the host has not confirmed.
    """
    if type(constraints) is not Constraints:
        raise ValueError
    adjacent: dict[_Node, list[_Node]] = {}
    for entries, person in ((constraints.links, False), (constraints.memberships, True)):
        for left, right in _edges(entries, person, photos, check):
            adjacent.setdefault(left, []).append(right)
            adjacent.setdefault(right, []).append(left)

    roots = {}
    people = {}
    for root in adjacent:
        if root in roots:
            continue
        pending = [root]
        roots[root] = root
        has_person = False
        while pending:
            check()
            node = pending.pop()
            if node[0]:
                if has_person:
                    raise Contradiction
                has_person = True
                people[root] = node[1]
            for neighbor in adjacent[node]:
                if neighbor not in roots:
                    roots[neighbor] = root
                    pending.append(neighbor)

    blocked = {}
    for entries, person in ((constraints.separations, False), (constraints.rejections, True)):
        for left, right in _edges(entries, person, photos, check):
            first, second = roots.get(left, left), roots.get(right, right)
            if first == second:
                raise Contradiction
            blocked.setdefault(first, set()).add(second)
            blocked.setdefault(second, set()).add(first)
    components = {}
    for key in photos:
        check()
        components[key] = roots.get((False, key), (False, key))
    return components, people, blocked


def exclusions(
    constraints: Constraints, photos: Mapping[str, str], query: str, check: Callable[[], None],
) -> set[str]:
    """Reduce owner constraints to the forbidden rows for one search."""
    roots, _, conflicts = decisions(constraints, photos, check)
    blocked = conflicts.get(roots[query], ())
    excluded = set()
    for key, root in roots.items():
        check()
        if root in blocked:
            excluded.add(key)
    return excluded
