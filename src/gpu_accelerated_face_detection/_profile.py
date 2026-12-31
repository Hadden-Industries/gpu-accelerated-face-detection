"""Validate the internal adapter's reviewed profile before exposing it."""

import math
import re

from .analysis import Description, Policy, ReferenceSettings, Space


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
        or not all(map(_identifier, description.operations))
        or description.operations != (
            ("analyze", "reembed") if description.reference is not None else ("analyze",)
        )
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

    dimensions = _validate_scoring(description.spaces, description.policy)
    settings = description.reference
    if settings is not None and (
        type(settings) is not ReferenceSettings or len(dimensions) != 1
        or type(settings.tiles) is not bool or type(settings.weighted) is not bool
        or (settings.tiles and (
            not _finite(settings.minimum_iou) or not 0 < settings.minimum_iou <= 1
            or not _finite(settings.point_tolerance) or not 0 <= settings.point_tolerance < 1
        ))
        or (not settings.tiles and (
            settings.minimum_iou is not None or settings.point_tolerance is not None or settings.weighted
        ))
        or type(settings.long_edge) is not int or not 1 <= settings.long_edge <= 1600
        or type(settings.geometry) is not str or settings.geometry != "upright-five-v1"
    ):
        raise ValueError

    return dimensions


def _validate_scoring(spaces: tuple[Space, ...], policy: Policy | None) -> dict[str, int]:
    """Bind immutable vector layouts and ordered weights for inference or comparison."""
    if type(spaces) is not tuple or not spaces:
        raise ValueError
    dimensions = {}
    for space in spaces:
        if (
            type(space) is not Space or not _identifier(space.id) or space.id in dimensions
            or type(space.dimension) is not int or space.dimension < 1
            or type(space.layout) is not str or space.layout != "fp32-le"
        ):
            raise ValueError
        dimensions[space.id] = space.dimension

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
