"""Validate scoped owner decisions without converting hints into identity edges."""

from collections.abc import Callable, Iterator, Mapping

from ._profile import _identifier
from .gallery import Constraints


# A person ID and an observation ID may have the same spelling.
type _Node = tuple[bool, str]
type _Edge = tuple[_Node, _Node]


def _edges(
    entries: tuple[tuple[str, str], ...], person: bool, photos: Mapping[str, str],
    check: Callable[[], None],
) -> Iterator[_Edge]:
    """Reject repeated undirected facts and out-of-scope observation references."""
    if type(entries) is not tuple:
        raise ValueError
    seen = set()
    for entry in entries:
        check()
        if type(entry) is not tuple or len(entry) != 2 or not all(map(_identifier, entry)):
            raise ValueError
        left, right = entry
        if left not in photos or (not person and right not in photos):
            raise ValueError
        edge = ((False, left), (person, right))
        endpoints = frozenset(edge)
        if len(endpoints) != 2 or endpoints in seen:
            raise ValueError
        seen.add(endpoints)
        yield edge


def exclusions(
    constraints: Constraints, photos: Mapping[str, str], query: str, check: Callable[[], None],
) -> set[str]:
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
                    raise ValueError
                has_person = True
            for neighbor in adjacent[node]:
                if neighbor not in roots:
                    roots[neighbor] = root
                    pending.append(neighbor)

    source = roots.get((False, query), (False, query))
    blocked = set()
    for entries, person in ((constraints.separations, False), (constraints.rejections, True)):
        for left, right in _edges(entries, person, photos, check):
            first, second = roots.get(left, left), roots.get(right, right)
            if first == second:
                raise ValueError
            if first == source:
                blocked.add(second)
            if second == source:
                blocked.add(first)
    excluded = set()
    for person, key in blocked:
        # A separated singleton need not appear in the positive graph.
        if not person:
            excluded.add(key)
    for node, root in roots.items():
        check()
        if not node[0] and root in blocked:
            excluded.add(node[1])
    return excluded
