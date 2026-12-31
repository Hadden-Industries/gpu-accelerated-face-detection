"""Private adapter boundary for a preverified local installation."""

import errno
import hashlib
import math
import struct
import sys
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, get_args

from ._profile import _finite, _identifier, _validate_profile
from .analysis import (
    UNIT_NORM_TOLERANCE, Analysis, AnalysisFailure, AnalyzeRequest, Description,
    FailureStage, FailureStatus, Geometry, MissingReason, Observation, Pair, QualityCues,
    QualityTier, Reembedding, ReembedRequest,
)
from .gallery import Proposal, ProposeFailure, ProposeRequest, RankFailure, Ranking, RankRequest

if TYPE_CHECKING:
    from ._reference import Reference


# Preserve rows until validation so repeated keys cannot silently overwrite a face.
type _Rows = tuple[tuple[str, Observation], ...]
type _Compute = Callable[[int, int, memoryview], tuple[_Rows, tuple[Pair, ...]]]


class _MappingReader[T]:
    """Poll on entry and after successful reads, before another reader can run.

    Keep key validation with each consumer and let a failing read propagate
    without a later probe obscuring its error.
    """

    def __init__(self, source: Mapping[str, T], check: Callable[[], None] | None):
        if not isinstance(source, Mapping):
            raise ValueError
        self.source = source
        self.check = check
        if check is not None:
            check()
        self.expected = len(source)
        if check is not None:
            check()
        self.keys = iter(source)
        if check is not None:
            check()

    def __iter__(self):
        return self

    def __next__(self) -> str:
        try:
            key = next(self.keys)
        except StopIteration:
            pass
        else:
            if self.check is not None:
                self.check()
            return key
        # Leave the iterator's exception handler before calling the probe.
        if self.check is not None:
            self.check()
        raise StopIteration

    def __getitem__(self, key: str) -> T:
        value = self.source[key]
        if self.check is not None:
            self.check()
        return value


def _snapshot[T](
    source: Mapping[str, T], allowed: dict, check: Callable[[], None] | None = None,
) -> dict[str, T]:
    """Detach declared keys, rejecting repeated or incomplete iteration."""
    reader = _MappingReader(source, check)
    values = {}
    for key in reader:
        if type(key) is not str or key not in allowed or key in values:
            raise ValueError
        values[key] = reader[key]
    if len(values) != reader.expected:
        raise ValueError
    return values


def _pixels(request: AnalyzeRequest | ReembedRequest) -> memoryview | None:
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
    values = struct.unpack(f"<{dimension}f", payload)
    error = abs(math.hypot(*values) - 1.0)
    # Near either limit, hypot can round two distinct norms to the same float.
    # This guard selects exact evaluation only, never a wider admission band.
    if abs(error - UNIT_NORM_TOLERANCE) <= 2 * math.ulp(1.0):
        from fractions import Fraction

        tolerance = Fraction(str(UNIT_NORM_TOLERANCE))
        squared = sum(Fraction(value) ** 2 for value in values)
        return (1 - tolerance) ** 2 <= squared <= (1 + tolerance) ** 2
    return error <= UNIT_NORM_TOLERANCE


def _validate_geometry(face: Observation | Geometry, width: int, height: int) -> None:
    """Reject malformed upright geometry in either direction at the session boundary."""
    if type(face.box) is not tuple:
        raise ValueError
    left, top, right, bottom = face.box
    if not (
        all(map(_finite, face.box)) and 0 <= left < right <= width
        and 0 <= top < bottom <= height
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


def _poll(probe: Callable[[], bool | None]) -> None:
    """Keep caller failures separate from malformed input and missing providers."""
    if _invoke(probe, probe=True):
        raise CancelledError


def _stored(
    request: ReembedRequest, dimensions: dict[str, int], check: Callable[[], None],
) -> dict[str, Geometry]:
    """Snapshot unique IDs before inference. Reject malformed or unknown spaces."""
    if (
        type(request.spaces) is not tuple or len(request.spaces) != 1
        or not _identifier(request.spaces[0]) or request.spaces[0] not in dimensions
    ):
        raise ValueError
    reader = _MappingReader(request.geometry, check)
    result = {}
    for key in reader:
        if not _identifier(key) or key in result:
            raise ValueError
        face = reader[key]
        if (
            type(face) is not Geometry
            or not all(map(_identifier, (face.revision, face.detector, face.preprocessing)))
            or any(type(n) is not int or n <= 0 for n in (face.width, face.height))
        ):
            raise ValueError
        _validate_geometry(face, face.width, face.height)
        result[key] = face
    if len(result) != reader.expected:
        raise ValueError
    return result


def _reembed(
    reference: Reference, request: ReembedRequest, pixels: memoryview,
    stored: dict[str, Geometry], dimensions: dict[str, int], bindings: dict[str, str],
) -> Reembedding:
    """Keep the caller's key across each synchronous computation and validate before publication."""
    image = None
    space, = request.spaces
    vectors, missing = {}, {}
    for key, geometry in stored.items():
        if not reference.compatible(geometry, request.width, request.height):
            missing[key] = MappingProxyType({space: "incompatible-geometry"})
            continue
        if image is None:
            image = reference.frame(request.width, request.height, pixels)
        value = reference.reembed(image, geometry)
        if type(value) is bytes and _unit_vector(value, dimensions[space]):
            vectors[key] = MappingProxyType({space: value})
        elif type(value) is str and value in get_args(MissingReason):
            missing[key] = MappingProxyType({space: value})
        else:
            raise ValueError
    result = Reembedding(**bindings, vectors=MappingProxyType(vectors), missing=MappingProxyType(missing))
    reference.check()
    return result


def _observation(
    face: Observation, width: int, height: int, dimensions: dict[str, int],
) -> Observation:
    """Validate one detection and detach its mappings from adapter scratch."""
    if (
        type(face) is not Observation or not _finite(face.score)
        or not _valid_tier(face.tier)
    ):
        raise ValueError
    _validate_geometry(face, width, height)
    cues = face.cues
    if cues is not None and (
        type(cues) is not QualityCues or face.landmarks is None
        or not all(map(_finite, (cues.eye_distance, cues.roll_degrees,
                                cues.mean_luma, cues.laplacian_variance)))
        or cues.eye_distance <= 0 or not -90 <= cues.roll_degrees <= 90
        or not 0 <= cues.mean_luma <= 255 or cues.laplacian_variance < 0
    ):
        raise ValueError
    vectors = _vectors(face.vectors, dimensions)
    missing = _snapshot(face.missing, dimensions)
    if vectors.keys() & missing.keys() or vectors.keys() | missing.keys() != dimensions.keys():
        raise ValueError
    if any(type(code) is not str or code not in get_args(MissingReason) for code in missing.values()):
        raise ValueError
    return replace(face, vectors=MappingProxyType(vectors), missing=MappingProxyType(missing))


def _valid_tier(value: object) -> bool:
    """Only plain contract labels cross the session boundary."""
    return type(value) is str and value in get_args(QualityTier)


def _vectors(
    source: Mapping[str, bytes], dimensions: dict[str, int], check: Callable[[], None] | None = None,
) -> dict[str, bytes]:
    """Snapshot unique branch bindings without copying immutable payloads."""
    vectors = _snapshot(source, dimensions, check)
    if any(not _unit_vector(value, dimensions[key]) for key, value in vectors.items()):
        raise ValueError
    return vectors


def _observations(
    rows: _Rows, pairs: tuple[Pair, ...], width: int, height: int, dimensions: dict[str, int],
    check: Callable[[], None] | None = None,
) -> MappingProxyType[str, Observation]:
    """Reject the entire batch on a bad row, duplicate key or ambiguous hint."""
    if type(rows) is not tuple:
        raise ValueError
    observations = {}
    for row in rows:
        if check is not None:
            check()
        if type(row) is not tuple:
            raise ValueError
        key, face = row
        if not _identifier(key) or key in observations:
            raise ValueError
        observations[key] = _observation(face, width, height, dimensions)
    _validate_pairs(pairs, observations, check)
    return MappingProxyType(observations)


def _validate_pairs(
    pairs: tuple[Pair, ...], observations: Mapping, check: Callable[[], None] | None = None,
) -> None:
    """Validate unique hint endpoints before applying any photo-specific rules."""
    if type(pairs) is not tuple:
        raise ValueError
    seen = set()
    for pair in pairs:
        if check is not None:
            check()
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


class _SolverLimit(Exception):
    """The solver exhausted its search or representation capacity."""


class _LaunchResourceLimit(Exception):
    """Windows lacked resources to launch a worker without specifying memory."""


class _WorkerResourceLimit(Exception):
    """A created worker exhausted an unspecified Windows resource."""


def _resource_kind(error: BaseException) -> Literal["memory", "unspecified"] | None:
    """Classify allocation and system limits independently of the failing process."""
    if isinstance(error, _ParentResourceLimit):
        return "unspecified"
    if isinstance(error, MemoryError):
        return "memory"
    if isinstance(error, OSError):
        # A Windows code identifies the original failure before lossy errno translation.
        code = getattr(error, "winerror", None)
        # Open-file limits, system resources and quota do not identify memory.
        if code in (4, 1450, 1816) or (
            code is None and error.errno in (errno.EMFILE, errno.ENFILE)
        ):
            return "unspecified"
        # Allocation, pool, working set, pagefile and commit limits.
        if code in (8, 14, 635, 1451, 1452, 1453, 1454, 1455) or (
            code is None and error.errno == errno.ENOMEM
        ):
            return "memory"
    return None


def _dependency_kind(error: BaseException) -> Literal["runtime", "dependency"] | None:
    """Distinguish missing imports from missing files or native symbols after resource checks."""
    if isinstance(error, ImportError):
        return "runtime"
    if isinstance(error, FileNotFoundError):
        return "dependency"
    # Windows loader errors can be plain OSError even when a DLL or symbol is missing.
    if isinstance(error, OSError) and getattr(error, "winerror", None) in (
        126,   # ERROR_MOD_NOT_FOUND
        127,   # ERROR_PROC_NOT_FOUND
        182,   # ERROR_INVALID_ORDINAL
        1157,  # ERROR_DLL_NOT_FOUND
    ):
        return "dependency"
    return None


class _ParentResourceLimit(Exception):
    """The supplier hit a non-memory resource limit in this process."""


class _Boundary(Exception):
    """Private exception context for callbacks invoked during a caller handler."""


def _release_tracebacks(error: BaseException, marker: _Boundary | None = None) -> None:
    """Drop synchronous prefixes rooted at this handler, preserving previous uses.

    A detached task's own frames are its supplier's history. Neither package
    membership nor references to the same objects establish call ownership.
    """
    traceback = BaseException.__traceback__
    context = BaseException.__context__
    head = traceback.__get__(error)
    if head is None:
        return
    root = head.tb_frame
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        node = traceback.__get__(current)
        while node is not None:
            frame = node.tb_frame
            while frame is not None and frame is not root:
                frame = frame.f_back
            if frame is None:
                break
            node = node.tb_next
        traceback.__set__(current, node)
        if marker is not None and context.__get__(current) is marker:
            context.__set__(current, None)
        for link in (BaseException.__cause__, context):
            related = link.__get__(current)
            if related is not None:
                pending.append(related)
        if issubclass(type(current), BaseExceptionGroup):
            pending.extend(BaseExceptionGroup.exceptions.__get__(current))


def _invoke(callback, *args, probe=False):
    """Keep supplier exceptions out of resumable computation and caller handlers."""
    active = sys.exception()
    if active is None:
        return _call_supplier(callback, args, probe, None)
    previous = BaseException.__context__.__get__(active)
    # Python otherwise attaches the caller's active exception (including its
    # entire stack) to an error held indefinitely by a session callback.
    try:
        raise _Boundary
    except _Boundary as marker:
        marker.__traceback__ = marker.__context__ = None
        return _call_supplier(callback, args, probe, marker, active, previous)


def _call_supplier(callback, args, probe, marker, active=None, previous=None):
    """Translate while the exact supplier invocation is still on the stack."""
    try:
        try:
            result = callback(*args)
            return bool(result) if probe else result
        finally:
            # Python normally skips self-chaining on a re-raise. Undo only
            # our marker's substitution, even if the supplier caught the error.
            if active is not None and BaseException.__context__.__get__(active) is marker:
                BaseException.__context__.__set__(active, previous)
    except (Exception, AsyncCancelledError) as error:
        _release_tracebacks(error, marker)
        resource = _resource_kind(error)
        dependency = None if probe else _dependency_kind(error)
        if isinstance(error, (CancelledError, AsyncCancelledError)):
            signal = CancelledError
        elif resource == "memory":
            signal = MemoryError
        elif resource == "unspecified":
            signal = _ParentResourceLimit
        elif dependency == "runtime":
            signal = ImportError
        elif dependency == "dependency":
            signal = FileNotFoundError
        else:
            signal = RuntimeError
    # Outside the handler, so the fresh signal cannot chain back to the supplier.
    raise signal


def _failure(
    error: Exception | AsyncCancelledError, stage: FailureStage | Literal["rank", "propose"],
) -> tuple[FailureStatus, str]:
    """Classify a failure without retaining native exceptions."""
    _release_tracebacks(error)
    if isinstance(error, (CancelledError, AsyncCancelledError)):
        return "cancelled", f"{stage}-cancelled"
    if isinstance(error, _SolverLimit):
        return "resource-limit", f"{stage}-solver-limit"
    if isinstance(error, _LaunchResourceLimit):
        return "resource-limit", f"{stage}-launch-resource"
    if isinstance(error, _WorkerResourceLimit):
        return "resource-limit", f"{stage}-worker-resource"
    resource = _resource_kind(error)
    if resource == "memory":
        return "resource-limit", f"{stage}-memory"
    if resource == "unspecified":
        return "resource-limit", f"{stage}-parent-resource"
    # Stored geometry and the base-only gallery read caller mappings without
    # loading providers. A reader's missing file or module says nothing about availability.
    dependency = None if stage in ("binding", "rank", "propose") else _dependency_kind(error)
    if dependency == "runtime":
        return "unavailable", "runtime-unavailable"
    if dependency == "dependency":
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
        self._reference: Reference | None = None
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
            verified = MappingProxyType(snapshot)
            if description.reference is None:
                compute = _invoke(load, verified)
                if not callable(compute):
                    raise ValueError
            else:
                # Keep the optional numerical stack outside default discovery.
                from ._reference import Reference, _native

                compute = _native(load, verified)
                if type(compute) is not Reference or compute.profile is not description:
                    raise ValueError
                self._reference = compute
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
        return self._run(request, AnalyzeRequest)

    def reembed(self, request: ReembedRequest) -> Reembedding | AnalysisFailure:
        """Bind each vector directly to its caller's ID in a single atomic call."""
        return self._run(request, ReembedRequest)

    def rank(self, request: RankRequest) -> Ranking | RankFailure:
        """No numerical comparison provider was selected."""
        bindings = _gallery_bindings(request, self._description, RankRequest, RankFailure)
        if isinstance(bindings, RankFailure):
            return bindings
        return RankFailure(**bindings, status="unavailable", reason="rank-unavailable")

    def propose(self, request: ProposeRequest) -> Proposal | ProposeFailure:
        """No proposal policy was selected."""
        bindings = _gallery_bindings(request, self._description, ProposeRequest, ProposeFailure)
        if isinstance(bindings, ProposeFailure):
            return bindings
        return ProposeFailure(**bindings, status="unavailable", reason="propose-unavailable")

    def _run(self, request, expected):
        """Share operation admission, pixel lifetime and bounded failure reporting."""
        bindings = _request_bindings(request, "photo")
        operation = "reembed" if expected is ReembedRequest else "analyze"
        stage: FailureStage = "binding"
        pixels = None
        try:
            if type(request) is not expected or not all(map(_identifier, bindings.values())) or (
                self._description.profile is not None and bindings["profile"] != self._description.profile
            ):
                return AnalysisFailure(
                    **bindings, operation=operation, stage=stage, status="invalid-input", reason="request-binding",
                )
            stage = "rgb"
            pixels = _pixels(request)
            if pixels is None:
                return AnalysisFailure(
                    **bindings, operation=operation, stage=stage, status="invalid-input", reason="rgb-layout",
                )
            with pixels:
                if self._compute is None or (expected is ReembedRequest and self._reference is None):
                    stage, status, reason = self._disabled
                    return AnalysisFailure(**bindings, operation=operation, stage=stage, status=status, reason=reason)
                if expected is ReembedRequest:
                    stage = "binding"
                    try:
                        stored = _stored(request, self._dimensions, self._reference.check)
                    except (ValueError, TypeError, KeyError, OverflowError) as error:
                        _release_tracebacks(error)
                        return AnalysisFailure(
                            **bindings, operation=operation, stage=stage,
                            status="invalid-input", reason="stored-geometry-or-space",
                        )
                    stage = "analysis"
                    return _reembed(self._reference, request, pixels, stored, self._dimensions, bindings)
                stage = "analysis"
                if self._reference is None:
                    batch = _invoke(self._compute, request.width, request.height, pixels)
                else:
                    batch = self._reference(request.width, request.height, pixels)
            stage = "result"
            if type(batch) is not tuple:
                raise ValueError
            rows, pairs = batch
            observations = _observations(
                rows, pairs, request.width, request.height, self._dimensions,
                self._reference.check if self._reference is not None else None,
            )
            result = Analysis(**bindings, observations=observations, pairs=pairs)
            if self._reference is not None:
                self._reference.check()
            return result
        except (Exception, AsyncCancelledError) as error:
            status, reason = _failure(error, stage)
            return AnalysisFailure(**bindings, operation=operation, stage=stage, status=status, reason=reason)


def _request_bindings(request: object, field: Literal["photo", "revision"]) -> dict[str, str]:
    """Echo common plain strings from known records only, even on a wrong call."""
    bindings = {"token": "", "profile": "", field: ""}
    kind = type(request)
    if kind is AnalyzeRequest or kind is ReembedRequest or kind is RankRequest or kind is ProposeRequest:
        for name in bindings:
            value = getattr(request, name, "")
            # Pixel failures echo plain strings. Gallery calls echo only valid IDs.
            if type(value) is str and (field == "photo" or _identifier(value)):
                bindings[name] = value
    return bindings


def _gallery_bindings[T](
    request, description: Description, expected: type, failure: type[T],
) -> dict[str, str] | T:
    """Check known bindings before provider availability or gallery access."""
    bindings = _request_bindings(request, "revision")
    if (
        type(request) is not expected or not all(bindings.values())
        or not _identifier(request.policy)
        or (description.profile is not None and bindings["profile"] != description.profile)
        or (description.policy is not None and request.policy != description.policy.id)
    ):
        return failure(**bindings, status="invalid-input", reason="request-binding")
    return bindings
