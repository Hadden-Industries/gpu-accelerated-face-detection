"""Private adapter boundary for a preverified local installation."""

import hashlib
import math
import struct
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from dataclasses import replace
from types import MappingProxyType
from typing import get_args

from ._profile import _finite, _identifier, _validate_profile
from .analysis import (
    UNIT_NORM_TOLERANCE, Analysis, AnalysisFailure, AnalyzeRequest, Description,
    FailureStage, FailureStatus, MissingReason, Observation, Pair, QualityTier,
)


# Preserve rows until validation so repeated keys cannot silently overwrite a face.
type _Rows = tuple[tuple[str, Observation], ...]
type _Compute = Callable[[int, int, memoryview], tuple[_Rows, tuple[Pair, ...]]]


def _snapshot[T](source: Mapping[str, T], allowed: dict) -> dict[str, T]:
    """Detach declared keys without letting dict conversion hide repetitions."""
    if not isinstance(source, Mapping):
        raise ValueError
    values = {}
    for key in source:
        if type(key) is not str or key not in allowed or key in values:
            raise ValueError
        values[key] = source[key]
    return values


def _pixels(request: AnalyzeRequest) -> memoryview | None:
    """Borrow a flat, read-only view or refuse before the adapter runs."""
    if type(request.rgb) is not bytes and type(request.rgb) is not memoryview:
        return None
    if any(type(n) is not int or n <= 0 for n in (request.width, request.height)):
        return None
    try:
        with memoryview(request.rgb) as view:
            if (
                view.format == "B"
                and view.ndim == 1
                and view.c_contiguous
                and view.nbytes == 3 * request.width * request.height
            ):
                return view.toreadonly()
    except (TypeError, ValueError, BufferError):
        # A caller may have already released its view.
        return None
    return None


def _unit_vector(payload: bytes, dimension: int) -> bool:
    """Check serialized FP32 values in their declared byte order."""
    if type(payload) is not bytes or len(payload) != 4 * dimension:
        return False
    norm = math.hypot(*struct.unpack(f"<{dimension}f", payload))
    return abs(norm - 1.0) <= UNIT_NORM_TOLERANCE


def _observation(
    face: Observation, width: int, height: int, dimensions: dict[str, int],
) -> Observation:
    """Validate one detection and detach its mappings from adapter scratch."""
    if type(face) is not Observation or type(face.box) is not tuple:
        raise ValueError
    left, top, right, bottom = face.box
    if not (
        all(map(_finite, face.box)) and 0 <= left < right <= width
        and 0 <= top < bottom <= height and _finite(face.score)
        and type(face.tier) is str and face.tier in get_args(QualityTier)
    ):
        raise ValueError
    if face.landmarks is not None:
        if type(face.landmarks) is not tuple or len(face.landmarks) != 5:
            raise ValueError
        for point in face.landmarks:
            if type(point) is not tuple or len(point) != 2 or not all(map(_finite, point)):
                raise ValueError
            x, y = point
            if not (0 <= x <= width and 0 <= y <= height):
                raise ValueError
        left_eye, right_eye, _, left_mouth, right_mouth = face.landmarks
        if left_eye[0] > right_eye[0] or left_mouth[0] > right_mouth[0]:
            raise ValueError

    vectors = _snapshot(face.vectors, dimensions)
    missing = _snapshot(face.missing, dimensions)
    if vectors.keys() & missing.keys() or vectors.keys() | missing.keys() != dimensions.keys():
        raise ValueError
    if any(type(code) is not str or code not in get_args(MissingReason) for code in missing.values()):
        raise ValueError
    if any(not _unit_vector(value, dimensions[key]) for key, value in vectors.items()):
        raise ValueError
    return replace(face, vectors=MappingProxyType(vectors), missing=MappingProxyType(missing))


def _observations(
    rows: _Rows, pairs: tuple[Pair, ...], width: int, height: int, dimensions: dict[str, int],
) -> MappingProxyType[str, Observation]:
    """Reject the entire batch on a bad row, duplicate key or ambiguous hint."""
    if type(rows) is not tuple or type(pairs) is not tuple:
        raise ValueError
    observations = {}
    for row in rows:
        if type(row) is not tuple:
            raise ValueError
        key, face = row
        if not _identifier(key) or key in observations:
            raise ValueError
        observations[key] = _observation(face, width, height, dimensions)
    seen = set()
    for pair in pairs:
        if (
            type(pair) is not Pair or type(pair.kind) is not str
            or pair.kind not in ("distinct", "possible-repeat", "unknown")
            or not _identifier(pair.first) or not _identifier(pair.second)
        ):
            raise ValueError
        endpoints = frozenset((pair.first, pair.second))
        if len(endpoints) != 2 or endpoints in seen or not endpoints <= observations.keys():
            raise ValueError
        seen.add(endpoints)
    return MappingProxyType(observations)


def _failure(
    error: Exception | AsyncCancelledError, stage: FailureStage,
) -> tuple[FailureStatus, str]:
    """Classify a failure without retaining native exceptions."""
    if isinstance(error, (CancelledError, AsyncCancelledError)):
        return "cancelled", f"{stage}-cancelled"
    if isinstance(error, MemoryError):
        return "resource-limit", f"{stage}-memory"
    if isinstance(error, ImportError):
        return "unavailable", "runtime-unavailable"
    if isinstance(error, FileNotFoundError):
        # A missing file after byte verification can be a provider DLL.
        return "unavailable", "assets-unavailable" if stage == "assets" else "dependency-unavailable"
    if isinstance(error, (ValueError, TypeError, OverflowError)):
        if stage == "assets":
            return "unavailable", "assets-unavailable"
        if stage == "result":
            return "failed", "invalid-result"
    return "failed", f"{stage}-failed"


class _Session:
    """Bind the approved profile to its adapter, which borrows pixels for one call."""

    def __init__(
        self, description: Description | None, *,
        assets: Mapping[str, bytes] | None = None,
        load: Callable[[Mapping[str, bytes]], _Compute] | None = None,
    ):
        """Use a trusted local loader only with a reviewed profile and exact bytes.

        Refuse malformed manifests before loading. Missing or changed assets
        disable analysis. The loader must verify provider placement and decline
        any fallback before returning a synchronous callable.
        """
        self._compute: _Compute | None = None
        self._disabled: tuple[FailureStage, FailureStatus, str] = (
            "preflight", "unavailable", "runtime-unavailable",
        )
        self._dimensions: dict[str, int] = {}
        self._description = Description(
            profile=None, detector=None, preprocessing=None, weights=(), spaces=(),
            policy=None, providers=(), operations=(),
        )
        if description is None:
            if load is not None or assets is not None:
                raise ValueError("missing profile")
            return
        try:
            self._dimensions = _validate_profile(description)
            self._description = replace(description, providers=(), operations=())
        except (TypeError, ValueError, OverflowError):
            raise ValueError("invalid profile") from None
        except (Exception, AsyncCancelledError) as error:
            self._disabled = ("profile", *_failure(error, "profile"))
            return

        if load is None:
            return

        # Hash and load the same immutable bytes, never reopen a changed path.
        stage: FailureStage = "assets"
        try:
            snapshot = _snapshot(assets, dict(description.weights)) if assets is not None else {}
            if len(snapshot) != len(description.weights) or any(
                type(snapshot.get(name)) is not bytes
                or hashlib.sha256(snapshot[name]).hexdigest() != digest
                for name, digest in description.weights
            ):
                self._disabled = (stage, "unavailable", "assets-unavailable")
                return
            stage = "load"
            compute = load(MappingProxyType(snapshot))
            if not callable(compute):
                raise ValueError
        except (Exception, AsyncCancelledError) as error:
            self._disabled = (stage, *_failure(error, stage))
            return
        self._compute = compute
        self._description = description

    def describe(self) -> Description:
        """Return the configuration actually available to this session."""
        return self._description

    def analyze(self, request: AnalyzeRequest) -> Analysis | AnalysisFailure:
        """Check request bindings and publish only complete local results."""
        bindings = dict(token="", profile="", photo="")
        stage: FailureStage = "binding"
        try:
            if type(request) is AnalyzeRequest:
                for name in bindings:
                    value = getattr(request, name)
                    if type(value) is str:
                        bindings[name] = value
            if not all(map(_identifier, bindings.values())) or (
                self._description.profile is not None and request.profile != self._description.profile
            ):
                return AnalysisFailure(
                    **bindings, stage=stage, status="invalid-input", reason="request-binding",
                )
            stage = "rgb"
            pixels = _pixels(request)
            if pixels is None:
                return AnalysisFailure(
                    **bindings, stage=stage, status="invalid-input", reason="rgb-layout",
                )
            with pixels:
                if self._compute is None:
                    stage, status, reason = self._disabled
                    return AnalysisFailure(**bindings, stage=stage, status=status, reason=reason)
                stage = "analysis"
                batch = self._compute(request.width, request.height, pixels)
            stage = "result"
            if type(batch) is not tuple:
                raise ValueError
            rows, pairs = batch
            observations = _observations(
                rows, pairs, request.width, request.height, self._dimensions,
            )
            return Analysis(**bindings, observations=observations, pairs=pairs)
        except (Exception, AsyncCancelledError) as error:
            status, reason = _failure(error, stage)
            return AnalysisFailure(**bindings, stage=stage, status=status, reason=reason)
