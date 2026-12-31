"""Offline synthetic face-compute/1 conformance examples for C1 through C4."""

import math
import struct
from dataclasses import replace

import gpu_accelerated_face_detection as package
from . import analysis as a, gallery as g
from ._session import _Session


def _check(condition: bool, case: str) -> None:
    """Keep the checks active even when Python runs with optimization."""
    if not condition:
        raise RuntimeError(f"{case} synthetic check failed")


def _unit(score: float) -> bytes:
    """Against [1, 0] this vector scores approximately the given decimal."""
    return struct.pack("<ff", score, math.sqrt(1 - score**2))


_X = a.Space(id="x", dimension=2)
_HINTS = (
    a.Pair(first="b1", second="b2", kind="possible-repeat"),
    a.Pair(first="b1", second="b3", kind="distinct"),
    a.Pair(first="b2", second="b3", kind="distinct"),
)


def _pixels() -> None:
    """C1 and C4. Substitute only synthetic adapter output behind real validation."""
    profile = a.Description(
        profile="markers-1", detector="markers", preprocessing="rgb8",
        # A known byte string exercises asset admission without a trained model.
        weights=(("marker", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),),
        spaces=(_X,), policy=a.Policy(id="dot", weights=(("x", 1.),), thresholds=()),
        providers=("synthetic",), operations=("analyze",),
    )
    faces = tuple(
        (key, a.Observation(box=(i, 0, i + 1, 1), score=.99, tier="clear",
                            vectors={"x": _unit(score)}, missing={}))
        for i, (key, score) in enumerate((("b1", 1.), ("b2", .99), ("b3", .98)))
    )
    calls = []

    def compute(width, height, rgb):
        calls.append((width, height))
        match rgb[0]:
            case 1:
                return faces, _HINTS
            case 2:
                return (), ()
            case 3:
                raise RuntimeError
            case 4:
                return faces + faces[:1], ()
            case _:
                raise ValueError

    session = _Session(profile, assets={"marker": b"abc"}, load=lambda _: compute)
    _check(session.describe() == profile, "C1 discovery")
    request = a.AnalyzeRequest(
        token="t1", profile="markers-1", photo="B", width=3, height=1, rgb=bytes([1]) * 9,
    )
    _check(session.analyze(request) == a.Analysis(
        token="t1", profile="markers-1", photo="B", observations=dict(faces), pairs=_HINTS,
    ), "C1 observations")
    empty = replace(request, token="t2", photo="E", rgb=bytes([2]) * 9)
    _check(session.analyze(empty) == a.Analysis(
        token="t2", profile="markers-1", photo="E", observations={}, pairs=(),
    ), "C1 empty")
    for sample, status, stage, reason in (
        (replace(request, token="t3", photo="F", rgb=bytes([3]) * 9),
         "failed", "analysis", "analysis-failed"),
        (replace(request, token="t4", photo="G", rgb=bytes([4]) * 9),
         "failed", "result", "invalid-result"),
        (replace(request, token="t5", rgb=b""), "invalid-input", "rgb", "rgb-layout"),
        (replace(request, token="t6", profile="other"), "invalid-input", "binding", "request-binding"),
    ):
        _check(session.analyze(sample) == a.AnalysisFailure(
            token=sample.token, profile=sample.profile, photo=sample.photo,
            status=status, stage=stage, reason=reason,
        ), "C1/C4 " + stage)
    _check(calls == [(3, 1)] * 4, "C4 admission")


def _gallery(*, cancelled=None) -> a.Session:
    """Explicit synthetic thresholds also enable proposal checks."""
    return package.open_gallery_reference(
        profile="single-1", spaces=(_X,), cancelled=cancelled,
        policy=a.Policy(id="test-1", weights=(("x", 1.),), thresholds=(
            ("linkage", .8), ("attachment", .8), ("margin", .05), ("support", 2),
        )),
    )


def _rank(session, request, expected, coverage, ineligible):
    """C2. Check both photo reduction and the complete ordered face evidence."""
    result = session.rank(request)
    if not isinstance(result, g.Ranking):
        raise RuntimeError("C2 ranking unavailable")
    _check((result.token, result.profile, result.revision, result.coverage, result.ineligible)
           == (request.token, request.profile, request.revision, coverage, ineligible), "C2 scope")
    _check(len(result.hits) == len(expected), "C2 photo count")
    for hit, (photo, matches) in zip(result.hits, expected, strict=True):
        _check(hit.photo == photo and len(hit.matches) == len(matches)
               and hit.score == hit.matches[0].score, "C2 best face")
        for match, (key, score) in zip(hit.matches, matches, strict=True):
            _check(match.observation == key and abs(match.score - score) <= 1e-7, "C2 match")


def _ranking() -> None:
    """C2 and C4. Score, exclude, fuse and refuse incomplete or invalid evidence."""
    session = _gallery()
    query = g.Query(observation="q", photo="A", vectors={"x": _unit(1.)})
    rows = {
        key: g.GalleryRow(photo=photo, tier="clear", vectors={"x": _unit(score)})
        for key, photo, score in (("q", "A", 1.), ("b1", "B", .94), ("b2", "B", .93),
                                  ("c1", "C", .92), ("d1", "D", .91))
    }
    request = g.RankRequest(token="rank", profile="single-1", revision="r0", policy="test-1",
                            rows=rows, query=query, limit=3)
    tail = (("C", (("c1", .92),)), ("D", (("d1", .91),)))
    for i, (excluded, remaining) in enumerate((
        ((), (("B", (("b1", .94), ("b2", .93))),)),
        (("b1",), (("B", (("b2", .93),)),)),
        (("b1", "b2"), ()),
    )):
        sample = replace(request, token=f"rank{i}", revision=f"r{i}", constraints=g.Constraints(
            separations=tuple(g.ObservationPair(first="q", second=key) for key in excluded),
        ))
        _rank(session, sample, remaining + tail, g.Coverage(
            total=5, excluded=i + 1, ineligible=0, scored=4-i, passing=4-i, photos=len(remaining)+2,
        ), {})

    fused = package.open_gallery_reference(
        profile="dual-1", spaces=(_X, a.Space(id="y", dimension=2)),
        policy=a.Policy(id="weighted", weights=(("x", .75), ("y", .25)), thresholds=()),
    )
    row = g.GalleryRow(photo="B", tier="clear", vectors={"x": _unit(.8), "y": _unit(.4)})
    weighted = replace(request, token="fusion", profile="dual-1", revision="r3", policy="weighted",
                       rows={"b1": row}, query=replace(query, vectors={"x": _unit(1.), "y": _unit(1.)}))
    _rank(fused, weighted, (("B", (("b1", .7),)),), g.Coverage(
        total=1, excluded=0, ineligible=0, scored=1, passing=1, photos=1,
    ), {})
    missing = replace(weighted, token="missing", revision="r4",
                      rows={"b1": replace(row, vectors={"x": _unit(.8)})})
    _rank(fused, missing, (), g.Coverage(
        total=1, excluded=0, ineligible=1, scored=0, passing=0, photos=0,
    ), {"b1": "missing-branch"})
    _check(fused.rank(replace(weighted, token="query", query=query)) == g.RankFailure(
        token="query", profile="dual-1", revision="r3", status="unavailable", reason="missing-query-branch",
    ), "C2 missing query")
    for i, invalid in enumerate((struct.pack("<f", 1.), struct.pack("<ff", math.nan, 0.))):
        bad = replace(request, token=f"bad{i}", query=replace(query, vectors={"x": invalid}))
        _check(session.rank(bad) == g.RankFailure(
            token=bad.token, profile="single-1", revision="r0", status="invalid-input", reason="invalid-gallery",
        ), "C4 vector")
    _check(_gallery(cancelled=lambda: True).rank(request) == g.RankFailure(
        token="rank", profile="single-1", revision="r0", status="cancelled", reason="rank-cancelled",
    ), "C4 cancellation")


def _corrections() -> None:
    """C3. Replay the snapshot in fresh sessions, then apply owner decisions."""
    rows = {
        key: g.GalleryRow(photo="B", burst="B", tier="clear", vectors={"x": _unit(score)})
        for key, score in (("b1", 1.), ("b2", .99), ("b3", .98))
    }
    rows["w"] = g.GalleryRow(photo="W", burst="W", tier="weak", vectors={"x": _unit(.995)})
    original = g.ProposeRequest(
        token="before", profile="single-1", revision="old", policy="test-1",
        mode="reconcile", rows=rows, pairs=_HINTS, prototypes={},
    )
    late = _gallery().propose(original)
    _check(isinstance(late, g.Proposal) and late.revision == "old" and late.token == "before"
           and late.profile == "single-1" and late.groups == ()
           and late.unassigned == ("b1", "b2", "b3", "w")
           and all("possible-repeat" in late.review.get(k, ()) for k in ("b1", "b2")),
           "C3 hints")
    _check(_gallery().propose(original) == late, "C3 replay")
    owner = g.Constraints(
        links=(g.ObservationPair(first="b1", second="b2"),),
        separations=(g.ObservationPair(first="b1", second="b3"),),
    )
    for mode in ("incremental", "reconcile"):
        session = _gallery()
        corrected = replace(original, token=mode, revision="new", mode=mode, constraints=owner)
        result = session.propose(corrected)
        _check(isinstance(result, g.Proposal) and result.revision == "new"
               and result.token == mode and result.profile == "single-1"
               and result.unassigned == ("b3", "w")
               and result.groups == (g.Group(person=None, members=("b1", "b2"),
                                             exemplars=("b1",), scores=()),)
               and all("possible-repeat" not in result.review.get(k, ()) for k in ("b1", "b2")),
               "C3 correction")
        _check(_gallery().propose(corrected) == result, "C3 corrected replay")
        for i, forbidden in enumerate((
            (g.ObservationPair(first="b1", second="b3"),),
            (g.ObservationPair(first="b2", second="w"), g.ObservationPair(first="w", second="b3")),
        )):
            bad = replace(corrected, revision=f"conflict{i}",
                          constraints=replace(owner, links=owner.links + forbidden))
            _check(session.propose(bad) == g.ProposeFailure(
                token=mode, profile="single-1", revision=bad.revision,
                status="invalid-input", reason="contradictory-constraints",
            ), "C3 forbidden union")
        _check(session.propose(corrected) == result, "C3 retry")


def _main() -> None:
    """Report success only after every synthetic case completes."""
    _pixels()
    _ranking()
    _corrections()
    print("C1-C4 synthetic checks passed (CPU only)")


if __name__ == "__main__":
    _main()
