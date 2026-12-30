"""Validate the internal adapter's reviewed profile before exposing it."""

import math
import re

from .analysis import Description, Policy, Space


def _identifier(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _finite(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _entries(entries: tuple) -> dict:
    """Convert immutable named entries only after checking for duplicate IDs."""
    if type(entries) is not tuple or any(
        type(entry) is not tuple or len(entry) != 2 or not _identifier(entry[0])
        for entry in entries
    ):
        raise ValueError
    values = dict(entries)
    if len(values) != len(entries):
        raise ValueError
    return values


def _validate_profile(description: Description) -> dict[str, int]:
    """Return vector dimensions or reject an inconsistent adapter configuration."""
    if (
        type(description) is not Description
        or type(description.contract) is not str or description.contract != "face-compute/1"
        or type(description.operations) is not tuple
        or not all(map(_identifier, description.operations)) or description.operations != ("analyze",)
        or type(description.providers) is not tuple
        or not description.providers
        or not all(map(_identifier, description.providers))
        or not all(map(_identifier, (
            description.profile, description.detector, description.preprocessing,
        )))
    ):
        raise ValueError
    digests = _entries(description.weights)
    if not digests or any(
        type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest)
        for digest in digests.values()
    ):
        raise ValueError

    if type(description.spaces) is not tuple or not description.spaces:
        raise ValueError
    dimensions = {}
    for space in description.spaces:
        if (
            type(space) is not Space or not _identifier(space.id) or space.id in dimensions
            or type(space.dimension) is not int or space.dimension < 1
            or type(space.layout) is not str or space.layout != "fp32-le"
        ):
            raise ValueError
        dimensions[space.id] = space.dimension

    policy = description.policy
    if type(policy) is not Policy or not _identifier(policy.id):
        raise ValueError
    weights = _entries(policy.weights)
    if (
        not weights or not weights.keys() <= dimensions.keys()
        or not all(_finite(value) and value >= 0 for value in weights.values())
        or math.fsum(weights.values()) != 1.0
        or not all(map(_finite, _entries(policy.thresholds).values()))
    ):
        raise ValueError
    return dimensions
