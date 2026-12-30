"""Private adapter boundary for a preverified local installation."""

import hashlib
import math
import re
import struct
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from dataclasses import replace
from types import MappingProxyType

from ._profile import _finite, _identifier, _validate_profile
from .analysis import (
    UNIT_NORM_TOLERANCE, Analysis, AnalysisFailure, AnalyzeRequest, Description,
    Observation, Pair,
)


# Preserve rows until validation so repeated keys cannot silently overwrite a face.
type _Rows = tuple[tuple[str, Observation], ...]
type _Compute = Callable[[int, int, memoryview], tuple[_Rows, tuple[Pair, ...]]]


def _pixels(request: AnalyzeRequest) -> memoryview | None:
    """Borrow a flat, read-only view or refuse before the adapter runs."""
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
        and 0 <= top < bottom <= height and _finite(face.score) and _identifier(face.tier)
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

    # Converting arbitrary iterables to dictionaries could conceal duplicate spaces.
    if not isinstance(face.vectors, Mapping) or not isinstance(face.missing, Mapping):
        raise ValueError
    vectors, missing = dict(face.vectors), dict(face.missing)
    if vectors.keys() & missing.keys() or vectors.keys() | missing.keys() != dimensions.keys():
        raise ValueError
    # A missing-vector code is a bounded label, never a native exception or path.
    if any(type(code) is not str or not re.fullmatch("[a-z][a-z0-9-]{0,63}", code)
           for code in missing.values()):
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
    for key, face in rows:
        if not _identifier(key) or key in observations:
            raise ValueError
        observations[key] = _observation(face, width, height, dimensions)
    seen = set()
    for pair in pairs:
        if type(pair) is not Pair or pair.kind not in ("distinct", "possible-repeat", "unknown"):
            raise ValueError
        endpoints = frozenset((pair.first, pair.second))
        if len(endpoints) != 2 or endpoints in seen or not endpoints <= observations.keys():
            raise ValueError
        seen.add(endpoints)
    return MappingProxyType(observations)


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
        self._unavailable = "runtime-unavailable"
        self._dimensions: dict[str, int] = {}
        if description is None:
            if load is not None or assets is not None:
                raise ValueError("missing profile")
            self._description = Description(
                profile=None, detector=None, preprocessing=None, weights=(), spaces=(),
                policy=None, providers=(), operations=(),
            )
            return
        try:
            self._dimensions = _validate_profile(description)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("invalid profile") from None

        self._description = replace(description, providers=(), operations=())
        if load is None:
            return

        # Hash and load the same immutable bytes, never reopen a changed path.
        snapshot = dict(assets) if assets is not None else {}
        if len(snapshot) != len(description.weights) or any(
            type(snapshot.get(name)) is not bytes
            or hashlib.sha256(snapshot[name]).hexdigest() != digest
            for name, digest in description.weights
        ):
            self._unavailable = "assets-unavailable"
            return
        try:
            compute = load(MappingProxyType(snapshot))
        except Exception:
            # Loading failures disable the capability without exposing native paths.
            return
        if not callable(compute):
            raise ValueError("invalid adapter")
        self._compute = compute
        self._description = description

    def describe(self) -> Description:
        """Return the configuration actually available to this session."""
        return self._description

    def analyze(self, request: AnalyzeRequest) -> Analysis | AnalysisFailure:
        """Check request bindings and publish only complete local results."""
        bindings = dict(token=request.token, profile=request.profile, photo=request.photo)
        if not all(map(_identifier, bindings.values())) or (
            self._description.profile is not None and request.profile != self._description.profile
        ):
            return AnalysisFailure(**bindings, status="invalid-input", reason="request-binding")
        pixels = _pixels(request)
        if pixels is None:
            return AnalysisFailure(**bindings, status="invalid-input", reason="rgb-layout")
        try:
            with pixels:
                if self._compute is None:
                    return AnalysisFailure(
                        **bindings, status="unavailable", reason=self._unavailable,
                    )
                batch = self._compute(request.width, request.height, pixels)
            rows, pairs = batch
            observations = _observations(
                rows, pairs, request.width, request.height, self._dimensions,
            )
        except CancelledError:
            return AnalysisFailure(**bindings, status="cancelled", reason="analysis-cancelled")
        except MemoryError:
            return AnalysisFailure(**bindings, status="resource-limit", reason="analysis-memory")
        except FileNotFoundError:
            return AnalysisFailure(**bindings, status="unavailable", reason="model-unavailable")
        except (ValueError, TypeError, OverflowError):
            return AnalysisFailure(**bindings, status="failed", reason="invalid-result")
        except Exception:
            # Native exceptions may disclose file paths or copies of caller data.
            return AnalysisFailure(**bindings, status="failed", reason="analysis-failed")
        return Analysis(**bindings, observations=observations, pairs=pairs)
