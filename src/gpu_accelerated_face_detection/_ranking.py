"""Gallery validation, shared FP32 comparison and exhaustive single-query ranking."""

import heapq
import math
import struct
from asyncio import CancelledError as AsyncCancelledError
from collections.abc import Callable
from fractions import Fraction
from types import MappingProxyType

from ._constraints import Contradiction, exclusions
from ._profile import _identifier
from ._session import (
    _MappingReader, _failure, _gallery_bindings, _poll, _release_tracebacks, _resource_kind,
    _valid_tier, _validate_pairs, _vectors,
)
from .analysis import Description
from .gallery import (
    Coverage, GalleryRow, Match, PhotoHit, Query, RankFailure, Ranking, RankRequest,
)


def _gallery(request: RankRequest, dimensions: dict[str, int], check: Callable[[], None]):
    """Read each caller mapping once, including self and incomplete rows."""
    query = request.query
    if (
        type(query) is not Query or not _identifier(query.observation) or not _identifier(query.photo)
        or type(request.limit) is not int or request.limit <= 0
        or type(request.offset) is not int or request.offset < 0
    ):
        raise ValueError
    source = query.vectors
    vectors = _vectors(source, dimensions, check)
    photos = {query.observation: query.photo}
    rows = _rows(request, dimensions, check, photos, query_snapshot=(source, vectors))
    if query.observation in rows:
        row = rows[query.observation]
        # Each side can supply a different subset. Only the query drives scoring.
        if row.photo != query.photo or any(
            row.vectors[space] != vectors[space] for space in row.vectors.keys() & vectors.keys()
        ):
            raise ValueError
    return vectors, rows, exclusions(request.constraints, photos, query.observation, check)


def _rows(request, dimensions, check, photos, *, query_snapshot=None):
    """Snapshot each vector reader once, validating every row and pair independently."""
    # Keep readers alive through admission so transient mappings cannot reuse an
    # earlier id. Caller mappings need not support hashing or equality.
    snapshots = {}
    if query_snapshot is not None:
        snapshots[id(query_snapshot[0])] = query_snapshot
    reader = _MappingReader(request.rows, check)
    rows = {}
    for key in reader:
        if not _identifier(key) or key in rows:
            raise ValueError
        row = reader[key]
        if (
            type(row) is not GalleryRow or not _identifier(row.photo) or not _valid_tier(row.tier)
            or (row.burst is not None and not _identifier(row.burst))
        ):
            raise ValueError
        source = row.vectors
        identity = id(source)
        if identity not in snapshots:
            snapshots[identity] = (source, _vectors(source, dimensions, check))
        payloads = snapshots[identity][1]
        rows[key] = GalleryRow(photo=row.photo, tier=row.tier, vectors=payloads, burst=row.burst)
        photos[key] = row.photo
    if len(rows) != reader.expected:
        raise ValueError
    _validate_pairs(request.pairs, photos, check)
    for pair in request.pairs:
        check()
        if photos[pair.first] != photos[pair.second]:
            raise ValueError
    return rows


def _ineligible(row, weights):
    """Explain why a row cannot contribute any similarity evidence."""
    if any(space not in row.vectors for space, _ in weights):
        return "missing-branch"
    if row.tier in ("uncertain", "unusable"):
        return row.tier
    return None


def _decode(payload: bytes) -> tuple[float, ...]:
    return struct.unpack(f"<{len(payload) // 4}f", payload)


def _dot(left, right, weights):
    """Score ordered decoded branches without renormalizing either operand."""
    terms = []
    for key, weight in weights:
        reference = math.sumprod(left[key], right[key])
        terms.append(weight * reference)
    return _score(terms)


def _score(terms):
    """Reduce weighted CPU references in policy order for both providers."""
    score = math.fsum(terms)
    if not math.isfinite(score):
        raise ValueError
    return score


def _require_parity(value, reference):
    """Enforce the inclusive eight-step FP32 error limit before weighting."""
    limit = 2**-20
    error = abs(value - reference)
    if not math.isfinite(value) or error > limit:
        raise ValueError
    # Subtraction can round a slightly excessive error onto the exact limit.
    if error == limit and abs(Fraction(value) - Fraction(reference)) > limit:
        raise ValueError


def _score_block(candidates, start, stop, branches, check):
    """FP32 products fit binary64. Sum weighted branch dots without renormalizing."""
    query, weights, products = branches

    def decoded():
        for index in range(start, stop):
            check()
            vectors = candidates[index][1].vectors
            yield {key: _decode(vectors[key]) for key, _ in weights}

    if products is None:
        return [_dot(query, row, weights) for row in decoded()]
    rows = list(decoded())
    terms = [[] for _ in rows]
    for key, weight in weights:
        inputs = [row[key] for row in rows]
        references = []
        for vector in inputs:
            check()
            references.append(math.sumprod(query[key], vector))
        column = products(query[key], inputs, check)
        # A probe, allocation or later dispatch can trigger a smaller retry.
        # Validate this entire bounded column first, even at zero weight.
        for value, reference in zip(column, references, strict=True):
            _require_parity(value, reference)
        check()
        for weighted, reference in zip(terms, references, strict=True):
            weighted.append(weight * reference)
    return [_score(weighted) for weighted in terms]


def _page(best, passing, request, check):
    """Materialize and order supporting evidence only for the requested originals."""
    if request.offset >= len(best):
        return ()
    selected = heapq.nsmallest(
        request.offset + request.limit, best, key=lambda photo: (-best[photo], photo),
    )[request.offset:]
    matches = {photo: [] for photo in selected}
    for photo, key, score in passing:
        check()
        if photo in matches:
            matches[photo].append(Match(observation=key, score=score))
    hits = []
    for photo, faces in matches.items():
        check()
        faces.sort(key=lambda face: (-face.score, face.observation))
        hits.append(PhotoHit(photo=photo, score=best[photo], matches=tuple(faces)))
    return tuple(hits)


def _compare(request, vectors, rows, blocked, policy, block_size, check, bindings, products):
    """Apply the optional inclusive policy cutoff to individual face scores."""
    branches = ({key: _decode(vectors[key]) for key, _ in policy.weights}, policy.weights, products)
    cutoff = dict(policy.thresholds).get("cutoff", -math.inf)
    candidates = []
    ineligible = {}
    excluded = 0
    for key, row in rows.items():
        check()
        if row.photo == request.query.photo or key in blocked:
            excluded += 1
        elif reason := _ineligible(row, policy.weights):
            ineligible[key] = reason
        else:
            candidates.append((key, row))

    best = {}
    passing = []
    start = 0
    while start < len(candidates):
        stop = min(start + block_size, len(candidates))
        width = stop - start
        check()
        scores = None
        try:
            scores = _score_block(candidates, start, stop, branches, check)
            if len(scores) != width:
                raise ValueError
            for score in scores:
                check()
                if type(score) is not float or not math.isfinite(score):
                    raise ValueError
                # Prepare the cursor before committing the match. Updating the
                # maximum is safe to repeat if the append runs out of memory.
                next_start = start + 1
                if score >= cutoff:
                    key, row = candidates[start]
                    if score > best.get(row.photo, -math.inf):
                        best[row.photo] = score
                    passing.append((row.photo, key, score))
                start = next_start
        except (MemoryError, OSError) as error:
            if _resource_kind(error) != "memory" or width == 1:
                raise
            _release_tracebacks(error)
            # Even the final unfinished face can benefit from a smaller buffer.
            block_size = width // 2
        finally:
            del scores

    coverage = Coverage(
        total=len(rows), excluded=excluded, ineligible=len(ineligible),
        scored=len(candidates), passing=len(passing), photos=len(best),
    )
    return Ranking(
        **bindings, hits=_page(best, passing, request, check),
        coverage=coverage, ineligible=MappingProxyType(ineligible),
    )


def _probe(cancelled):
    """Keep caller cancellation probe exceptions separate from input defects."""
    def check() -> None:
        if cancelled is not None:
            _poll(cancelled)
    return check


def rank(
    request: RankRequest, description: Description, dimensions: dict[str, int],
    block_size: int, cancelled: Callable[[], bool] | None, products=None,
) -> Ranking | RankFailure:
    """Check all caller data before scoring. Never publish partial results."""
    bindings = _gallery_bindings(request, description, RankRequest, RankFailure)
    if isinstance(bindings, RankFailure):
        return bindings
    policy = description.policy
    if policy is None:
        return RankFailure(**bindings, status="invalid-input", reason="request-binding")

    check = _probe(cancelled)
    try:
        check()
        try:
            vectors, rows, blocked = _gallery(request, dimensions, check)
        except Contradiction as error:
            _release_tracebacks(error)
            return RankFailure(**bindings, status="invalid-input", reason="contradictory-constraints")
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            _release_tracebacks(error)
            return RankFailure(**bindings, status="invalid-input", reason="invalid-gallery")
        if any(space not in vectors for space, _ in policy.weights):
            return RankFailure(**bindings, status="unavailable", reason="missing-query-branch")
        result = _compare(request, vectors, rows, blocked, policy, block_size, check, bindings, products)
        check()
        return result
    except (Exception, AsyncCancelledError) as error:
        status, reason = _failure(error, "rank")
        return RankFailure(**bindings, status=status, reason=reason)
