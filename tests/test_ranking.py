"""Independent face-compute/1 gallery fixtures with no models or image data."""

import asyncio
import errno
import gc
import math
import struct
import sys
import weakref
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

import gpu_accelerated_face_detection as package
from gpu_accelerated_face_detection import review
from gpu_accelerated_face_detection.analysis import AnalyzeRequest, Pair, Policy, ReembedRequest, Space
from gpu_accelerated_face_detection.gallery import (
    Constraints, Coverage, GalleryRow, ObservationPair, PersonConstraint,
    Query, RankFailure, Ranking, RankRequest,
)


SPACES = (Space(id="x", dimension=2),)
POLICY = Policy(id="p", weights=(("x", 1.0),), thresholds=())


def session(**options):
    return package.open_gallery_reference(**(
        dict(profile="f", spaces=SPACES, policy=POLICY) | options
    ))


@pytest.mark.parametrize("payload, accepted", [
    ("0000803f168b923baebafb35", True), ("0000803f168b923bafbafb35", False),
    ("57ff7f3f3195c839f0062034", False), ("57ff7f3f3195c839f1062034", True),
])
def test_exact_norm_admission(payload, accepted):
    """Adjacent FP32 tails straddle each decimal limit despite identical rounded norms."""
    from fractions import Fraction

    vector_bytes = bytes.fromhex(payload)
    squared = sum(Fraction(x) ** 2 for x in struct.unpack("<3f", vector_bytes))
    assert (99999**2 <= squared * 100000**2 <= 100001**2) == accepted
    active = session(spaces=(Space(id="x", dimension=3),))
    query = Query(observation="q", photo="A", vectors={"x": vector_bytes})
    result = active.rank(request(query=query, rows={}))
    assert result.status == ("ok" if accepted else "invalid-input")


def test_discovery_only_advertises_explicit_numerical_provider():
    assert package.open_session().describe().operations == ()
    assert hasattr(package, "open_gallery_reference")
    active = session()
    manifest = active.describe()
    assert manifest.operations == ("rank",)
    assert manifest.providers == ("cpu-float64",)
    assert (manifest.spaces, manifest.policy, manifest.profile) == (SPACES, POLICY, "f")
    assert manifest.weights == ()
    assert manifest.preprocessing is manifest.detector is manifest.reference is None
    assert active.analyze(AnalyzeRequest(
        token="t", profile="f", photo="A", width=1, height=1, rgb=b"rgb",
    )).status == "unavailable"
    for option in (
        {"profile": " "}, {"block_size": 0}, {"block_size": True},
        {"spaces": SPACES * 2}, {"spaces": list(SPACES)},
        {"policy": replace(POLICY, weights=(("x", 0.9),))},
        {"policy": replace(POLICY, weights=(("x", 0.5), ("x", 0.5)))},
        {"policy": replace(POLICY, thresholds=(("cutoff", math.inf),))},
    ):
        with pytest.raises(ValueError):
            session(**option)


def vector(s):
    return struct.pack("<ff", s, math.sqrt(1 - s * s))


def row(photo, score):
    return GalleryRow(photo=photo, tier="clear", vectors={"x": vector(score)})


def request(**changes):
    return RankRequest(**(dict(
        token="t", profile="f", revision="r1", policy="p", limit=3,
        query=Query(observation="q", photo="A", vectors={"x": vector(1)}),
        rows={
            "a2": row("A", .99), "b2": row("B", .93), "d1": row("D", .91),
            "q": row("A", 1), "c1": row("C", .92), "b1": row("B", .94),
        },
    ) | changes))


def test_review_score_bands_use_unrounded_boundaries():
    for boundary, below, at in ((.50, "possible", "first"), (.40, "expanded", "possible")):
        assert review.band_for_score(math.nextafter(boundary, -math.inf)) == below
        assert review.band_for_score(boundary) == at
        assert review.band_for_score(math.nextafter(boundary, math.inf)) == at
    assert review.band_for_score(math.nextafter(1., math.inf)) == "first"
    assert review.band_for_score(0) == "expanded"
    for invalid in (math.inf, -math.inf, math.nan, True, ".50", None, 10**400):
        with pytest.raises(ValueError):
            review.band_for_score(invalid)


def test_review_ranking_keeps_reduced_photo_order_support_and_binding():
    ranking = session(block_size=1).rank(request(limit=5, rows={
        "self": row("A", 1), "best": row("B", .99), "other": row("B", .45),
        "c2": row("C", .50), "d": row("D", .50), "c1": row("C", .50),
        "c3": row("C", .20), "negative": row("E", -.25),
        "unsure": replace(row("F", .90), tier="uncertain"),
    }, constraints=Constraints(separations=(ObservationPair(first="q", second="best"),))))
    assert isinstance(ranking, Ranking)
    assert ranking.coverage == Coverage(total=9, excluded=2, ineligible=1, scored=6, passing=6, photos=4)
    assert ranking.ineligible == {"unsure": "uncertain"}
    page = review.present_ranking(ranking)
    assert isinstance(page, review.RankingReview)
    assert page.ranking is ranking
    assert [hit.photo for hit in page.first] == ["C", "D"]
    assert [match.observation for match in page.first[0].matches] == ["c1", "c2", "c3"]
    assert [hit.photo for hit in page.possible] == ["B"]
    assert [match.observation for match in page.possible[0].matches] == ["other"]
    assert [hit.photo for hit in page.expanded] == ["E"]
    assert page.expanded[0].score == -.25
    hits = page.first + page.possible + page.expanded
    assert all(a is b for a, b in zip(hits, ranking.hits, strict=True))
    assert "score" not in repr(page)
    with pytest.raises(AttributeError):
        page.first = ()


def test_review_ranking_respects_page_cutoff_empty_and_failure():
    rows = {"b": row("B", .70), "c": row("C", .45), "d": row("D", .20)}
    active = session()
    middle = review.present_ranking(active.rank(request(rows=rows, offset=1, limit=1)))
    assert middle.first == middle.expanded == ()
    assert [hit.photo for hit in middle.possible] == ["C"]
    assert middle.ranking.coverage.photos == 3
    filtered = session(policy=replace(POLICY, thresholds=(("cutoff", .50),)))
    top = review.present_ranking(filtered.rank(request(rows=rows)))
    assert [hit.photo for hit in top.first] == ["B"]
    assert top.possible == top.expanded == ()
    empty = review.present_ranking(active.rank(request(rows={})))
    assert empty.first == empty.possible == empty.expanded == ()
    failure = active.rank(request(profile="wrong"))
    assert isinstance(failure, RankFailure)
    assert review.present_ranking(failure) is failure


def cuda_session(**options):
    return package.open_gallery_cuda(**(
        dict(profile="f", spaces=SPACES, policy=POLICY) | options
    ))


def test_cuda_requires_explicit_runtime_and_validates_bindings_first(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert hasattr(package, "open_gallery_cuda")
    active = cuda_session()
    assert "torch" not in sys.modules
    assert active.describe().operations == active.describe().providers == ()
    assert active.rank(request(rows=None)).reason == "rank-unavailable"
    assert active.rank(request(policy="other", rows=None)).reason == "request-binding"
    assert active.rank(request(profile="other", rows=None)).reason == "request-binding"
    for settings in (dict(device_index=True), dict(device_index=-1), dict(block_size=0)):
        with pytest.raises(ValueError):
            cuda_session(**settings)


@pytest.fixture
def torch_stub(monkeypatch):
    """Emulate just the device boundary. Keep gallery and parity decisions real."""
    class Tensor:
        def __init__(self, data, *, dtype, device):
            self.data, self.dtype, self.device = data, dtype, device
            self.shape = (len(data), len(data[0]))

        def tolist(self):
            runtime.pending = False
            return self.data

    def current_stream(device):
        assert device == ("cuda", 0)
        return SimpleNamespace(synchronize=lambda: setattr(runtime, "pending", False))

    def mm(left, right):
        assert left.dtype == right.dtype == "float32"
        assert left.device == right.device == ("cuda", 0)
        runtime.widths.append(len(left.data))
        runtime.pending = True
        if len(left.data) > runtime.capacity:
            raise runtime.OutOfMemoryError("private")
        values = [[sum(x * y for x, (y,) in zip(row, right.data, strict=True)) + runtime.error]
                  for row in left.data]
        result = Tensor(values, dtype=left.dtype, device=left.device)
        if runtime.damage:
            runtime.damage(result)
        return result

    def autocast(device_type, *, enabled):
        assert device_type == "cuda" and enabled is False
        return nullcontext()

    runtime = SimpleNamespace(
        __version__="2.16.0+cu132", version=SimpleNamespace(cuda="13.2"),
        cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                             current_stream=current_stream),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee"))),
        device=lambda kind, index: (kind, index), float32="float32", tensor=Tensor,
        mm=mm, autocast=autocast, OutOfMemoryError=type("OOM", (RuntimeError,), {}),
        widths=[], capacity=256, damage=None, error=0.0, pending=False,
    )
    monkeypatch.setitem(sys.modules, "torch", runtime)
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    return runtime


def test_cuda_probe_and_dispatch_fail_closed(torch_stub):
    assert not cuda_session(device_index=1).describe().operations
    active = cuda_session()
    assert active.describe().operations == ("rank",)
    assert active.describe().providers == ("torch-cuda:0-float32", "cpu-float64")
    assert torch_stub.widths
    torch_stub.backends.cuda.matmul.fp32_precision = "tf32"
    assert not cuda_session().describe().operations
    assert active.rank(request()).status == "failed"
    assert torch_stub.backends.cuda.matmul.fp32_precision == "tf32"
    torch_stub.backends.cuda.matmul.fp32_precision = "ieee"
    torch_stub.error = .1
    assert not cuda_session().describe().operations
    torch_stub.error = 0
    torch_stub.version.cuda = "13.1"
    assert not cuda_session().describe().operations
    torch_stub.version.cuda = "13.2"
    torch_stub.__version__ = "other"
    assert not cuda_session().describe().operations


@pytest.mark.parametrize("flag", ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE"])
def test_cuda_refuses_forced_tf32_before_matrix_product(torch_stub, monkeypatch, flag):
    active = cuda_session()
    torch_stub.widths.clear()
    monkeypatch.setenv(flag, "1")
    assert not cuda_session().describe().operations
    assert active.rank(request()).reason == "rank-failed"
    assert not torch_stub.widths


def test_cuda_checks_each_weighted_branch_even_when_deviations_cancel(torch_stub):
    policy = replace(POLICY, weights=(("x", .5), ("y", .5)))
    active = cuda_session(spaces=SPACES + (Space(id="y", dimension=2),), policy=policy)
    sample = request(
        query=replace(request().query, vectors={"x": vector(1), "y": vector(1)}),
        rows={"f": replace(row("B", 1), vectors={"x": vector(.5), "y": vector(0)})},
    )
    assert active.rank(sample).hits[0].score == .25
    assert torch_stub.widths[-2:] == [1, 1]
    torch_stub.widths.clear()
    torch_stub.error = 2**-18
    torch_stub.damage = lambda _: setattr(torch_stub, "error", -torch_stub.error)
    assert active.rank(sample).reason == "rank-failed"
    assert torch_stub.widths == [1]


@pytest.mark.parametrize("corrupt", [False, True])
def test_cuda_branch_validation_precedes_later_oom_retry(torch_stub, corrupt):
    settings = dict(spaces=SPACES + (Space(id="y", dimension=2),),
                    policy=replace(POLICY, weights=(("x", .5), ("y", .5))))
    vectors = {"x": vector(1), "y": vector(0)}
    sample = request(query=replace(request().query, vectors=vectors),
                     rows={p: replace(row(p, 1), vectors=vectors) for p in "BC"})
    active = cuda_session(**settings)
    torch_stub.widths.clear()

    def damage(result):
        if corrupt and torch_stub.widths == [2]:
            result.data[0][0] = math.nan
        if torch_stub.widths == [2, 2]:
            raise torch_stub.OutOfMemoryError

    torch_stub.damage = damage
    result = active.rank(sample)
    if corrupt:
        assert result.status == "failed"
        assert torch_stub.widths == [2]
    else:
        assert result == session(**settings).rank(sample)
        assert torch_stub.widths == [2, 2, 1, 1, 1, 1]


@pytest.mark.parametrize("forced", [None, math.nan, 2**-20], ids=["clean", "nan", "outside"])
def test_cuda_validates_entire_branch_before_retryable_probe(torch_stub, forced):
    settings = dict(spaces=SPACES + (Space(id="y", dimension=2),),
                    policy=replace(POLICY, weights=(("x", 1.), ("y", 0.))))
    query = replace(request().query, vectors={"x": vector(1), "y": vector(1)})
    sample = request(query=query, rows={
        p: replace(row(p, 1), vectors={"x": vector(.5), "y": vector(-2**-80)})
        for p in "BC"
    })
    probed = False

    def cancelled():
        nonlocal probed
        if not probed and torch_stub.widths == [2, 2]:
            probed = True
            raise MemoryError
        return False

    def damage(result):
        if forced is not None and torch_stub.widths == [2, 2]:
            result.data[-1][0] = forced

    active = cuda_session(cancelled=cancelled, **settings)
    torch_stub.widths.clear()
    torch_stub.damage = damage
    result = active.rank(sample)
    if forced is None:
        assert probed and result == session(**settings).rank(sample)
        assert torch_stub.widths == [2, 2, 1, 1, 1, 1]
    else:
        assert result.status == "failed"
        assert not probed and torch_stub.widths == [2, 2]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-2**-80, 0., 2**-80], ids=["outside", "equal", "inside"])
def test_cuda_exact_inclusive_error_limit(torch_stub, sign, offset):
    active = cuda_session()
    observed = sign * 2**-20
    sample = request(rows={"b": row("B", sign * offset)})
    torch_stub.damage = lambda result: result.data[0].__setitem__(0, observed)
    result = active.rank(sample)
    if offset < 0:
        assert result.reason == "rank-failed"
    else:
        assert result == session().rank(sample)
        assert result.hits[0].score == sign * offset


def test_cuda_scans_only_eligible_rows_and_publishes_reference_scores(torch_stub):
    policy = replace(POLICY, thresholds=(("cutoff", .5),))
    sample = request(rows={
        "self": row("A", 1), "excluded": row("B", 1), "other": row("B", .5),
        "tie": row("C", .5), "below": row("D", 0), "reflection": row("C", .5),
    }, constraints=Constraints(separations=(ObservationPair(first="q", second="excluded"),)))
    active = cuda_session(policy=policy)
    torch_stub.widths.clear()
    torch_stub.error = -2**-21
    torch_stub.capacity = 1
    result = active.rank(sample)
    assert torch_stub.widths == [4, 2, 1, 1, 1, 1]
    assert result == session(policy=policy).rank(sample)
    assert [(h.photo, h.score) for h in result.hits] == [("B", .5), ("C", .5)]
    torch_stub.capacity = 0
    assert active.rank(sample).reason == "rank-memory"


@pytest.mark.parametrize("damage", [
    lambda t: setattr(t, "device", "cpu"), lambda t: setattr(t, "dtype", "float16"),
    lambda t: setattr(t, "shape", (1,)), lambda t: t.data[0].__setitem__(0, math.nan),
    lambda t: t.data[0].__setitem__(0, 1 + 2**-19),
])
def test_cuda_checks_even_zero_weight_branches(torch_stub, damage):
    policy = replace(POLICY, weights=(("x", 1.), ("y", 0.)))
    active = cuda_session(spaces=SPACES + (Space(id="y", dimension=2),), policy=policy)
    vectors = {"x": vector(.5), "y": vector(1)}
    sample = request(query=replace(request().query, vectors=vectors),
                     rows={"f": replace(row("B", 1), vectors=vectors)})
    torch_stub.widths.clear()
    torch_stub.damage = lambda t: damage(t) if len(torch_stub.widths) == 2 else None
    assert active.rank(sample).reason == "rank-failed"
    assert torch_stub.widths == [1, 1]


def test_cuda_cancellation_after_dispatch_discards_block(torch_stub):
    pending = []

    def cancelled():
        if torch_stub.widths:
            pending.append(torch_stub.pending)
            return True
        return False

    active = cuda_session(block_size=2, cancelled=cancelled)
    torch_stub.widths.clear()
    assert active.rank(request()).status == "cancelled"
    assert torch_stub.widths == [2]
    assert pending == [False]
    assert not torch_stub.pending


@pytest.mark.parametrize("event_failure", [False, True])
@pytest.mark.parametrize("dispatch, cleanup, expected", [
    ("metadata", MemoryError, "rank-failed"),
    ("metadata", "torch-oom", "rank-failed"),
    ("metadata", OSError, "rank-failed"),
    (MemoryError, MemoryError, "rank-failed"),
    (KeyboardInterrupt, MemoryError, KeyboardInterrupt),
    (SystemExit, "torch-oom", SystemExit),
    ("metadata", KeyboardInterrupt, KeyboardInterrupt),
    (MemoryError, SystemExit, SystemExit),
    (AsyncCancelledError, MemoryError, "rank-cancelled"),
    ("metadata", CancelledError, "rank-cancelled"),
])
def test_cuda_failed_settlement_ends_call(torch_stub, dispatch, cleanup, expected, event_failure):
    probes = []

    def cancelled():
        if torch_stub.widths:
            probes.append("after dispatch")
        return False

    active = cuda_session(block_size=2, cancelled=cancelled)
    torch_stub.widths.clear()
    stream = torch_stub.cuda.current_stream
    faults = []

    def damage(result):
        if len(torch_stub.widths) == 1:
            if dispatch == "metadata":
                result.shape = (1,)
            else:
                raise dispatch("private")

    def fail():
        assert torch_stub.pending
        kind = torch_stub.OutOfMemoryError if cleanup == "torch-oom" else cleanup
        error = kind(errno.ENOMEM, "private")
        faults.append(error)
        raise error

    waits = []

    def wait():
        waits.append(torch_stub.pending)
        if event_failure:
            raise MemoryError("private")
        torch_stub.pending = False

    captured = SimpleNamespace(synchronize=fail, record_event=lambda: SimpleNamespace(synchronize=wait))
    torch_stub.damage = damage
    torch_stub.cuda.current_stream = lambda device: captured
    if isinstance(expected, str):
        result = active.rank(request())
        assert isinstance(result, RankFailure) and result.reason == expected
        assert "private" not in repr(result)
        assert faults[0].__traceback__ is None
    else:
        with pytest.raises(expected):
            active.rank(request())
    assert torch_stub.widths == [2] and len(faults) == 1
    assert waits == [True] and torch_stub.pending is event_failure and not probes

    # External recovery precedes any new request.
    stream(("cuda", 0)).synchronize()
    torch_stub.cuda.current_stream = stream
    torch_stub.damage = None
    assert active.rank(request()) == cuda_session().rank(request()) == session().rank(request())


@pytest.mark.parametrize("event_error", [KeyboardInterrupt, MemoryError])
def test_cuda_failed_wait_preserves_history_and_event_interrupt(torch_stub, event_error):
    active = cuda_session()
    dispatch = RuntimeError()
    cleanup = MemoryError()
    fence = event_error()

    def fail(error):
        raise error

    try:
        fail(cleanup)
    except MemoryError:
        prior = cleanup.__traceback__

    torch_stub.damage = lambda result: fail(dispatch)
    torch_stub.cuda.current_stream = lambda device: SimpleNamespace(
        synchronize=lambda: fail(cleanup),
        record_event=lambda: SimpleNamespace(synchronize=lambda: fail(fence)),
    )
    if event_error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt) as caught:
            active.rank(request())
        assert caught.value is fence
    else:
        assert active.rank(request()).reason == "rank-failed"
        assert dispatch.__traceback__ is fence.__traceback__ is None
        assert cleanup.__traceback__ is prior


@pytest.mark.parametrize("failure", ["dispatch", "metadata", "transfer"])
def test_cuda_settles_dispatch_on_failure(torch_stub, failure):
    active = cuda_session()

    def fail():
        raise RuntimeError

    def damage(result):
        if failure == "dispatch":
            fail()
        elif failure == "metadata":
            result.shape = (1,)
        else:
            result.tolist = fail

    torch_stub.damage = damage
    assert active.rank(request()).reason == "rank-failed"
    assert not torch_stub.pending


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("to_rank", [False, True])
def test_misrouted_requests_echo_only_shared_safe_bindings(operation, active, to_rank):
    probes = []
    provider = session(cancelled=lambda: probes.append(True)) if active else package.open_session()
    fields = dict(token="t", profile="f", photo="A", width=1, height=1, rgb=b"rgb")
    pixels = (AnalyzeRequest(**fields) if operation == "analyze"
              else ReembedRequest(**fields, geometry={}, spaces=("x",)))
    call = provider.rank if to_rank else getattr(provider, operation)
    sample = pixels if to_rank else request()
    refused = call(sample)
    assert (refused.status, refused.reason) == ("invalid-input", "request-binding")
    assert refused.operation == ("rank" if to_rank else operation)
    assert (refused.token, refused.profile) == ("t", "f")
    assert (refused.revision if to_rank else refused.photo) == ""
    assert call(replace(sample, token=b"private")).token == ""
    assert not probes


@pytest.mark.parametrize("policy", ["  ", b"p"])
def test_policy_binding_precedes_availability_and_gallery_access(policy):
    probes = []
    for provider in (package.open_session(), session(cancelled=lambda: probes.append(True))):
        result = provider.rank(request(policy=policy, rows=None))
        assert (result.status, result.reason) == ("invalid-input", "request-binding")
    assert not probes


def test_rank_never_probes_unknown_objects():
    attempts = []

    class Unknown:
        def __getattribute__(self, name):
            attempts.append(name)
            raise AssertionError

    for provider in (package.open_session(), session()):
        failure = provider.rank(Unknown())
        assert failure.status == "invalid-input"
        assert (failure.token, failure.profile, failure.revision) == ("", "", "")
    assert not attempts


@pytest.mark.parametrize("width", [1, 2, 4, 6])
def test_c2_and_worked_example(width):
    active = session(block_size=width)
    sample = request()
    assert package.open_session().rank(sample).status == "unavailable"
    result = active.rank(sample)
    assert isinstance(result, Ranking)
    assert (result.token, result.profile, result.revision, result.operation) == ("t", "f", "r1", "rank")
    assert result.coverage == Coverage(total=6, excluded=2, ineligible=0, scored=4, passing=4, photos=3)
    assert [hit.photo for hit in result.hits] == ["B", "C", "D"]
    assert [hit.score for hit in result.hits] == pytest.approx([.94, .92, .91])
    assert [[m.observation for m in hit.matches] for hit in result.hits] == [["b1", "b2"], ["c1"], ["d1"]]
    assert [m.score for m in result.hits[0].matches] == pytest.approx([.94, .93])

    # The query need not be included in the filter. Two reflections on A
    # should never crowd C out of a three-original page.
    worked = request(
        query=replace(sample.query, photo="Z"),
        rows={"a1": row("A", .94), "a2": row("A", .93), "b": row("B", .92), "c": row("C", .91)},
    )
    assert [hit.photo for hit in active.rank(worked).hits] == ["A", "B", "C"]


@pytest.mark.parametrize(("removed", "photos", "first"), [
    (("b1",), ["B", "C", "D"], .93),
    (("b1", "b2"), ["C", "D"], .92),
    (("b1", "b2", "c1", "d1"), [], None),
])
def test_face_exclusions_before_reduction(removed, photos, first):
    decisions = Constraints(separations=tuple(ObservationPair(first="q", second=obs) for obs in removed))
    hints = (Pair(first="b1", second="b2", kind="possible-repeat"),)
    result = session().rank(request(constraints=decisions, pairs=hints))
    assert result.status == "ok"
    assert [hit.photo for hit in result.hits] == photos
    assert result.coverage.excluded == 2 + len(removed)
    if first is not None:
        assert result.hits[0].score == pytest.approx(first)
        expected = ["b2", "c1", "d1"] if photos[0] == "B" else ["c1", "d1"]
        assert [m.observation for hit in result.hits for m in hit.matches] == expected


def test_separations_and_person_rejections_are_symmetric_across_positive_components():
    # q and b1 both connect through other observations. c1 is separated
    # from b2 only, so composing the two negatives would wrongly hide C.
    common = dict(
        links=(ObservationPair(first="q", second="a2"), ObservationPair(first="b1", second="b2")),
        separations=(ObservationPair(first="c1", second="b2"),),
    )
    for constraints in (
        Constraints(
            links=common["links"],
            separations=(
                ObservationPair(first="b2", second="a2"),
                ObservationPair(first="c1", second="b2"),
            ),
        ),
        Constraints(
            **common,
            memberships=(PersonConstraint(observation="a2", person="P"),),
            rejections=(PersonConstraint(observation="b2", person="P"),),
        ),
        Constraints(
            **common,
            memberships=(PersonConstraint(observation="b2", person="P"),),
            rejections=(PersonConstraint(observation="a2", person="P"),),
        ),
        Constraints(
            memberships=(
                PersonConstraint(observation="q", person="P"),
                PersonConstraint(observation="a2", person="P"),
                PersonConstraint(observation="b1", person="Q"),
                PersonConstraint(observation="b2", person="Q"),
            ),
            separations=(ObservationPair(first="a2", second="b2"),),
        ),
    ):
        result = session().rank(request(
            constraints=constraints, pairs=(Pair(first="b1", second="b2", kind="distinct"),),
        ))
        assert [hit.photo for hit in result.hits] == ["C", "D"]


@pytest.mark.parametrize("constraints", [
    Constraints(
        links=(ObservationPair(first="a2", second="q"),),
        separations=(ObservationPair(first="q", second="a2"),),
    ),
    Constraints(
        links=(ObservationPair(first="b1", second="b2"),),
        memberships=(PersonConstraint(observation="b1", person="P"),),
        rejections=(PersonConstraint(observation="b2", person="P"),),
    ),
    Constraints(
        links=(ObservationPair(first="a2", second="q"),),
        memberships=(
            PersonConstraint(observation="a2", person="P"),
            PersonConstraint(observation="q", person="Q"),
        ),
    ),
    Constraints(
        separations=(
            ObservationPair(first="b1", second="b2"),
            ObservationPair(first="b2", second="b1"),
        ),
    ),
    Constraints(memberships=(PersonConstraint(observation="missing", person="P"),)),
    Constraints(links=(ObservationPair(first="b2", second="missing"),)),
    Constraints(rejections=(PersonConstraint(observation="q", person=" "),)),
])
def test_bad_decisions_are_atomic(constraints):
    active = session()
    assert active.rank(request(constraints=constraints)).status == "invalid-input"
    assert active.rank(request()).coverage.photos == 3


def test_observation_and_person_collision_requires_named_facts():
    rows = {"b": row("B", .99), "P": row("other", .97)}
    facts = Constraints(
        memberships=(PersonConstraint(observation="b", person="P"),),
        rejections=(PersonConstraint(person="P", observation="q"),),
    )
    sample = request(rows=rows, constraints=facts)
    active = session()
    result = active.rank(sample)
    assert [hit.photo for hit in result.hits] == ["other"]
    assert result.hits[0].matches[0].observation == "P"
    allowed = active.rank(replace(sample, constraints=replace(facts, rejections=())))
    assert [hit.photo for hit in allowed.hits] == ["B", "other"]
    for bad in (
        replace(facts, rejections=(("P", "q"),)),
        replace(facts, memberships=(("b", "P"),)),
        replace(facts, rejections=(ObservationPair(first="P", second="q"),)),
        replace(facts, memberships=facts.memberships * 2),
    ):
        failure = active.rank(replace(sample, constraints=bad))
        assert (failure.status, failure.reason) == ("invalid-input", "invalid-gallery")


@pytest.mark.parametrize("record, fields", [
    (ObservationPair, ("first", "second")), (PersonConstraint, ("observation", "person")),
])
def test_owner_facts_require_keywords_and_hide_ids(record, fields):
    with pytest.raises(TypeError):
        record("private-id", "other-id")
    fact = record(**dict(zip(fields, ("private-id", "other-id"))))
    assert "private-id" not in repr(fact) and "other-id" not in repr(fact)


def test_conflicting_owner_decisions_have_a_distinct_reason():
    facts = Constraints(
        links=(ObservationPair(first="a2", second="q"),),
        separations=(ObservationPair(first="q", second="a2"),),
    )
    result = session().rank(request(constraints=facts))
    assert (result.status, result.reason) == ("invalid-input", "contradictory-constraints")


def test_pressure_retries_same_block_without_losing_or_duplicating_evidence(monkeypatch):
    from gpu_accelerated_face_detection import _ranking

    actual = _ranking._score_block
    attempts = []
    capacity = 1

    def constrained(candidates, start, stop, branches, check):
        # Fail after computing a real block but before publishing its scores.
        attempts.append((start, stop))
        scores = actual(candidates, start, stop, branches, check)
        if stop - start > capacity:
            raise MemoryError("private")
        return scores

    monkeypatch.setattr(_ranking, "_score_block", constrained)
    active = session(block_size=8)
    result = active.rank(request())
    assert result.status == "ok"
    assert attempts == [(0, 4), (0, 2), (0, 1), (1, 2), (2, 3), (3, 4)]
    assert result.coverage.scored == result.coverage.passing == 4
    assert [m.observation for h in result.hits for m in h.matches] == ["b1", "b2", "c1", "d1"]
    capacity = 0
    failed = active.rank(request())
    assert failed.status == "resource-limit" and not hasattr(failed, "hits")
    assert "private" not in repr(failed)
    del active
    capacity = 4
    assert session().rank(request()) == result


def test_weighted_sum_preserves_small_terms_at_cancellation_boundary():
    spaces = tuple(Space(id=name, dimension=2) for name in "xyz")
    policy = Policy(id="p", weights=(("x", .25), ("y", .5), ("z", .25)), thresholds=())
    query = Query(observation="q", photo="A", vectors={name: vector(1) for name in "xyz"})
    # +1/4 + 2**-60 - 1/4 vanishes under naive left-to-right accumulation.
    payloads = {"x": vector(1), "y": vector(2**-59), "z": vector(-1)}
    result = session(spaces=spaces, policy=policy).rank(request(
        query=query, rows={"b": GalleryRow(photo="B", tier="weak", vectors=payloads)},
    ))
    assert result.hits[0].score == 2**-60


def test_stable_ties_after_reduction_and_revision_replay():
    active = session(block_size=2)
    rows = {"e": row("E", .91), "b3": row("B", .94), **request().rows}
    original = request(rows=rows, offset=1)
    first = active.rank(original)
    assert [h.photo for h in first.hits] == ["C", "D", "E"]
    assert first.coverage.photos == 4
    top = active.rank(replace(original, offset=0, limit=1))
    assert [m.observation for m in top.hits[0].matches] == ["b1", "b3", "b2"]
    changed = active.rank(request(rows=rows | {"d1": row("D", .97)}, revision="r2"))
    assert [h.photo for h in changed.hits] == ["D", "B", "C"]
    assert changed.revision == "r2"
    assert active.rank(original) == first
    assert active.rank(request(rows=rows, offset=4)).hits == ()


def test_false_fp32_tie_is_resolved_before_top_k_and_cutoff():
    q = struct.pack("<ff", .800000011920929, .6000000238418579)
    b = struct.pack("<ff", .6000000238418579, .800000011920929)
    z = struct.pack("<ff", .6000000834465027, .7999999523162842)
    sample = request(
        query=Query(observation="q", photo="A", vectors={"x": q}),
        rows={"b": GalleryRow(photo="B", tier="weak", vectors={"x": b}),
              "z": GalleryRow(photo="Z", tier="weak", vectors={"x": z})},
    )
    scores = [.9600000643730162, .960000052452088]
    assert struct.pack("<f", scores[0]) == struct.pack("<f", scores[1])
    assert [h.score for h in session().rank(sample).hits] == scores
    assert session().rank(replace(sample, limit=1)).hits[0].photo == "Z"
    for cutoff in (.96000006, scores[0]):
        policy = replace(POLICY, thresholds=(("cutoff", cutoff), ("other", 1.0)))
        result = session(policy=policy).rank(sample)
        assert [h.photo for h in result.hits] == ["Z"]
        assert result.coverage.scored == 2 and result.coverage.passing == 1


@pytest.mark.parametrize("weights", [(.75, .25), (1., 0.)])
def test_fusion_and_missing_branches(weights):
    spaces = SPACES + (Space(id="y", dimension=2),)
    policy = replace(POLICY, weights=(("x", weights[0]), ("y", weights[1])))
    active = session(spaces=spaces, policy=policy)
    query = Query(observation="q", photo="A", vectors={"x": vector(1), "y": vector(1)})
    b = GalleryRow(photo="B", tier="weak", vectors={"x": vector(.8), "y": vector(.4)})
    rows = {"b": b, "m": row("C", .9), "u": replace(b, tier="uncertain"),
            "i": replace(b, tier="unusable")}
    result = active.rank(request(query=query, rows=rows))
    assert result.coverage == Coverage(total=4, excluded=0, ineligible=3, scored=1, passing=1, photos=1)
    assert result.ineligible == {"m": "missing-branch", "u": "uncertain", "i": "unusable"}
    assert result.hits[0].score == pytest.approx(.7 if weights[1] else .8)
    with pytest.raises(TypeError):
        result.ineligible["m"] = "unusable"
    refused = active.rank(request(rows=rows))
    assert refused.status == "unavailable" and not hasattr(refused, "hits")


@pytest.mark.parametrize("extra", ["query", "row", "missing-required"])
def test_self_row_checks_only_shared_payloads_and_never_completes_query(extra):
    active = session(spaces=SPACES + (Space(id="y", dimension=2),))
    sample = request()
    both = {"x": vector(1), "y": vector(.5)}
    if extra == "query":
        sample = replace(sample, query=replace(sample.query, vectors=both))
    else:
        sample.rows["q"] = replace(sample.rows["q"], vectors=both)
        if extra == "missing-required":
            sample = replace(sample, query=replace(sample.query, vectors={"y": vector(.5)}))
    result = active.rank(sample)
    if extra == "missing-required":
        assert (result.status, result.reason) == ("unavailable", "missing-query-branch")
    else:
        assert result.status == "ok"
        assert result.coverage.excluded == 2 and result.coverage.scored == 4
        assert [hit.photo for hit in result.hits] == ["B", "C", "D"]


@pytest.mark.parametrize("alias", ["none", "self", "others", "both"])
def test_complete_gallery_reads_each_caller_value_once(alias):
    class Once(dict):
        def __eq__(self, other):
            raise AssertionError("caller mappings must not be compared")

        def __getitem__(self, key):
            if key in self.reads:
                raise AssertionError
            self.reads.add(key)
            return super().__getitem__(key)

        def __init__(self, **values):
            super().__init__(values)
            self.reads = set()

    query = replace(request().query, vectors=Once(x=vector(1)))
    vectors = Once(x=vector(.5))
    own = query.vectors if alias in ("self", "both") else Once(x=vector(1))
    other = vectors if alias in ("others", "both") else Once(x=vector(.5))
    rows = Once(b=replace(row("B", .5), vectors=vectors), q=replace(row("A", 1), vectors=own),
                c=replace(row("C", .5), vectors=other))
    active = session()
    sample = request(query=query, rows=rows)
    for revision, score in (("r1", .5), ("r2", .75)):
        vectors["x"] = vector(score)
        result = active.rank(replace(sample, revision=revision))
        assert result.status == "ok"
        assert [(hit.photo, hit.score) for hit in result.hits] == [
            ("B", score), ("C", score if other is vectors else .5),
        ]
        assert rows.reads == {"b", "q", "c"}
        assert vectors.reads == other.reads == query.vectors.reads == own.reads == {"x"}
        for source in (rows, vectors, other, query.vectors, own):
            source.reads.clear()


@pytest.mark.parametrize("change", [{"photo": "B"}, {"tier": "bad"}, {"vectors": {"x": vector(.5)}}])
def test_self_row_requires_independent_validation(change):
    query = request().query
    own = replace(row("A", 1), vectors=query.vectors)
    sample = request(query=query, rows={"q": replace(own, **change)})
    assert session().rank(sample).status == "invalid-input"


def test_transient_vector_readers_keep_distinct_scores_and_are_released():
    readers = []

    class Vectors(dict):
        pass

    class Rows(dict):
        def __getitem__(self, key):
            vectors = Vectors(x=vector(super().__getitem__(key)))
            readers.append(weakref.ref(vectors))
            return replace(row(key, 1), vectors=vectors)

    active = session()
    result = active.rank(request(rows=Rows(B=.25, C=.75, D=.5)))
    assert [(hit.photo, hit.score) for hit in result.hits] == [("C", .75), ("D", .5), ("B", .25)]
    gc.collect()
    assert len(readers) == 3 and all(ref() is None for ref in readers)


@pytest.mark.parametrize("target", ["rows", "query", "excluded-row"])
def test_rank_reader_failure(target):
    class Rows(dict):
        def __len__(self):
            raise FileNotFoundError("private")

    class Vectors(dict):
        def __iter__(self):
            raise ImportError("private")

    active = session()
    sample = request()
    if target == "rows":
        broken = replace(sample, rows=Rows(sample.rows))
    elif target == "query":
        broken = replace(sample, query=replace(sample.query, vectors=Vectors(sample.query.vectors)))
    else:
        row = sample.rows["a2"]
        broken = replace(sample, rows={"a2": replace(row, vectors=Vectors(row.vectors))})
    result = active.rank(broken)
    assert (result.status, result.reason) == ("failed", "rank-failed")
    assert "private" not in repr(result)
    assert active.rank(sample).status == "ok"


@pytest.mark.parametrize("target", ["rows", "query", "excluded-row"])
def test_truncated_mapping_refused_before_scoring(target, monkeypatch):
    from gpu_accelerated_face_detection import _ranking

    class Truncated(dict):
        def __iter__(self):
            yield next(super().__iter__())

    attempts = []
    monkeypatch.setattr(_ranking, "_score_block", lambda *args: attempts.append(True))
    sample = request()
    vectors = Truncated(x=vector(1), y=vector(.5))
    if target == "rows":
        sample = replace(sample, rows=Truncated(b=row("B", .8), c=row("C", .9)))
    elif target == "query":
        sample = replace(sample, query=replace(sample.query, vectors=vectors))
    else:
        sample.rows["a2"] = replace(sample.rows["a2"], vectors=vectors)
    result = session(spaces=SPACES + (Space(id="y", dimension=2),)).rank(sample)
    assert not attempts
    assert (result.status, result.reason) == ("invalid-input", "invalid-gallery")


class Repeated(dict):
    """Expose duplicate IDs through iteration before conversion can erase them."""

    def __iter__(self):
        yield from super().__iter__()
        yield from super().__iter__()


@pytest.mark.parametrize("changes", [
    {"token": True}, {"revision": "  "}, {"profile": "other"}, {"policy": "other"},
    {"limit": False}, {"limit": 0}, {"offset": -1}, {"offset": True},
    {"rows": Repeated(request().rows)}, {"rows": {" ": row("A", .2)}},
    {"rows": {"b": replace(row("B", .5), tier="invalid")}},
    {"rows": {"b": replace(row("B", .5), burst=False)}},
    {"rows": {"q": row("B", 1)}}, {"rows": {"q": row("A", .9)}},
    {"query": replace(request().query, vectors={"x": b"bad"})},
    {"pairs": (Pair(first="b1", second="c1", kind="distinct"),)},
    {"pairs": (Pair(first="b1", second="missing", kind="unknown"),)},
    {"pairs": (Pair(first="b1", second="b2", kind="distinct"),
               Pair(first="b2", second="b1", kind="possible-repeat"))},
])
def test_invalid_requests_refuse_atomically(changes):
    result = session().rank(request(**changes))
    assert isinstance(result, RankFailure)
    assert result.status == "invalid-input"


@pytest.mark.parametrize("payloads", [
    {"x": b"private"}, {"x": struct.pack("<ff", math.nan, 0)},
    {"x": struct.pack("<ff", math.inf, 0)}, {"x": struct.pack(">ff", 1, 0)},
    {"x": struct.pack("<ff", .99998, 0)}, {"x": bytearray(vector(1))},
    {"other": vector(1)}, Repeated(x=vector(1)),
])
def test_even_excluded_rows_must_have_valid_supplied_vectors(payloads):
    for key in ("a2", "b1"):
        rows = request().rows
        rows[key] = replace(rows[key], vectors=payloads)
        constraints = Constraints(separations=(ObservationPair(first="q", second="b1"),))
        result = session().rank(request(rows=rows, constraints=constraints))
        assert result.status == "invalid-input"
        assert "private" not in repr(result) and not hasattr(result, "hits")


@pytest.mark.parametrize("phase", ["validation", "scoring", "publication"])
def test_cancellation_prevents_publication_and_permits_reuse(monkeypatch, phase):
    from gpu_accelerated_face_detection import _ranking

    stopped = False
    if phase == "validation":
        class CancellingRows(dict):
            def __getitem__(self, key):
                nonlocal stopped
                stopped = True
                return super().__getitem__(key)

        sample = request(rows=CancellingRows(request().rows))
    else:
        sample = request()
        target = "_score_block" if phase == "scoring" else "_page"
        actual = getattr(_ranking, target)

        def stop_after(*args):
            nonlocal stopped
            result = actual(*args)
            stopped = True
            return result

        monkeypatch.setattr(_ranking, target, stop_after)
    active = session(block_size=1, cancelled=lambda: stopped)
    result = active.rank(sample)
    assert result.status == "cancelled" and not hasattr(result, "hits")
    stopped = False
    monkeypatch.undo()
    assert active.rank(request()).coverage.photos == 3


def test_offline_nonretention_and_bounded_diagnostics(monkeypatch):
    import socket

    class Rows(dict):
        pass

    def unexpected(*args):
        raise AssertionError("unexpected external access")

    monkeypatch.setattr(socket, "socket", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr("builtins.open", unexpected)
    active = session()
    rows = Rows({"sensitive": row("private", .5)})
    borrowed = weakref.ref(rows)
    sample = request(rows=rows, revision="hidden")
    result = active.rank(sample)
    assert result.hits[0].photo == "private"
    for record in (sample, result, result.hits[0], result.hits[0].matches[0]):
        assert all(label not in repr(record) for label in ("private", "sensitive", "hidden"))
    del sample, rows
    gc.collect()
    assert borrowed() is None

    def failure():
        raise RuntimeError("private")

    refusal = session(cancelled=failure).rank(request())
    assert refusal.status == "failed"
    assert "private" not in repr(refusal)


@pytest.mark.parametrize("error, status, reason", [
    (ValueError("private"), "failed", "rank-failed"),
    (FileNotFoundError("private"), "failed", "rank-failed"),
    (ImportError("private"), "failed", "rank-failed"),
    *((OSError(0, "private", None, code), "failed", "rank-failed") for code in (126, 127, 182, 1157)),
    (OSError(errno.ENOMEM, "private"), "resource-limit", "rank-memory"),
    (OSError(errno.EMFILE, "private"), "resource-limit", "rank-parent-resource"),
    (CancelledError(), "cancelled", "rank-cancelled"),
    (AsyncCancelledError(), "cancelled", "rank-cancelled"),
])
def test_cancellation_probe_failure_during_gallery_read(error, status, reason):
    failed = False

    class Rows(dict):
        def __getitem__(self, key):
            nonlocal failed
            failed = True
            return super().__getitem__(key)

    def probe():
        if failed:
            raise error
        return False

    active = session(cancelled=probe)
    borrowed = []
    for _ in range(3):
        failed = False
        rows = Rows(request().rows)
        borrowed.append(weakref.ref(rows))
        result = active.rank(request(rows=rows))
        assert (result.status, result.reason) == (status, reason)
        assert "private" not in repr(result)
        del rows
    gc.collect()
    assert all(ref() is None for ref in borrowed)
    failed = False
    assert active.rank(request()).status == "ok"


@pytest.mark.parametrize("use_session", [False, True])
@pytest.mark.parametrize("rows_in_handler", [False, True])
def test_probe_in_caller_handler_keeps_only_caller_owned_history(use_session, rows_in_handler):
    class Rows(dict):
        pass

    def invoke(holder, rows):
        if rows is None:
            rows = Rows(request().rows)
        if use_session:
            assert holder.rank(request(rows=rows)).status == "cancelled"
        else:
            try:
                holder[0]()
            except CancelledError as repeated:
                # Isolate Python's implicit link from the direct call's stack.
                repeated.__traceback__ = None
        return weakref.ref(rows)

    def exercise():
        error = CancelledError()
        cause = RuntimeError()
        error.__cause__ = cause

        def probe():
            raise error

        holder = session(cancelled=probe) if use_session else [probe]
        rows = Rows(request().rows) if rows_in_handler else None
        try:
            raise KeyError
        except KeyError as ambient:
            prior = ambient.__traceback__
            borrowed = invoke(holder, rows)
            assert error.__traceback__ is None
            assert error.__context__ is ambient
            assert error.__cause__ is cause
            assert ambient.__traceback__ is prior
            assert prior.tb_next is None
        return holder, borrowed, weakref.ref(error)

    holder, borrowed, retained = exercise()
    gc.collect()
    assert retained() is not None
    assert (borrowed() is not None) is rows_in_handler
    del holder
    gc.collect()
    assert retained() is None and borrowed() is None


@pytest.mark.parametrize("use_session", [False, True])
@pytest.mark.parametrize("kind", [CancelledError, AsyncCancelledError, MemoryError])
def test_probe_bare_raise_uses_caller_exception(use_session, kind):
    seen = []

    def probe():
        seen.append(sys.exception())
        raise

    try:
        raise kind
    except kind as ambient:
        prior = ambient.__traceback__
        if use_session:
            result = session(cancelled=probe).rank(request())
            assert result.status == ("resource-limit" if kind is MemoryError else "cancelled")
            assert ambient.__traceback__ is prior
        else:
            with pytest.raises(kind) as caught:
                probe()
            assert caught.value is ambient
        assert seen == [ambient]


@pytest.mark.parametrize("use_session", [False, True])
def test_probe_interrupt_keeps_caller_context(use_session):
    def probe():
        raise KeyboardInterrupt

    try:
        raise OSError
    except OSError as ambient:
        with pytest.raises(KeyboardInterrupt) as caught:
            if use_session:
                session(cancelled=probe).rank(request())
            else:
                probe()
        assert caught.value.__context__ is ambient


@pytest.mark.parametrize("use_session", [False, True])
@pytest.mark.parametrize("mode, kind, status", [
    ("raise", CancelledError, "cancelled"),
    ("cause", MemoryError, "resource-limit"),
    ("replace", RuntimeError, "failed"),
    ("truth", AsyncCancelledError, "cancelled"),
    ("handled", ValueError, "cancelled"),
])
def test_probe_reraising_active_error_preserves_caller_context(use_session, mode, kind, status):
    error = kind()
    original = OSError()
    cause = LookupError()
    replacement = KeyError()

    class Answer:
        def __bool__(self):
            raise error

    def probe():
        if mode == "truth":
            return Answer()
        if mode == "cause":
            raise error from cause
        try:
            raise error
        except kind:
            if mode == "handled":
                return True
            if mode == "replace":
                error.__context__ = replacement
            raise

    try:
        try:
            raise original
        except OSError:
            raise error
    except kind:
        assert error.__context__ is original
        prior = error.__traceback__
        if use_session:
            assert session(cancelled=probe).rank(request()).status == status
            if mode != "handled":
                assert error.__traceback__ is prior
        else:
            try:
                answer = bool(probe())
            except kind as repeated:
                assert repeated is error and mode != "handled"
            else:
                assert answer and mode == "handled"
        assert error.__context__ is (replacement if mode == "replace" else original)
        assert error.__cause__ is (cause if mode == "cause" else None)


def test_future_preserves_previous_evaluation_failure():
    from gpu_accelerated_face_detection import evaluation as ev

    photo = ev.Photo("p", "e", "f", (ev.Face("a", (0, 0, 20, 10), "a"),))
    scope = ev.Scope((photo,), (), (), (ev.Probe("a", "known"),))
    run = ev.Run("single", (ev.ImageResult("p", ()),), (), (), (ev.Query("a", None),), (), 0, 1)
    with asyncio.Runner() as runner:
        future = runner.get_loop().create_future()
        try:
            ev.score(scope, run, ev.Point(.5, .8))
        except ValueError as error:
            prior = error.__traceback__
            future.set_exception(error)
        assert future.done()
        assert session(cancelled=future.result).rank(request()).status == "failed"
        assert future.exception().__traceback__ is prior


@pytest.mark.parametrize("chain", ["cause", "context", "group", "future", "wrapped-future"])
@pytest.mark.parametrize("generator_history", [True, False])
def test_nested_probe_failure_preserves_only_prior_traceback(chain, generator_history):
    class Rows(dict):
        pass

    error = ValueError()

    def history():
        try:
            raise error
        except ValueError:
            yield error.__traceback__

    if generator_history:
        prior, = history()
    else:
        try:
            raise error
        except ValueError:
            prior = error.__traceback__

    def probe():
        if chain == "wrapped-future":
            return future.result()
        try:
            raise error
        except ValueError:
            if chain == "cause":
                raise RuntimeError from error
            if chain == "context":
                raise RuntimeError from None
        raise ExceptionGroup("probe", [error])

    with asyncio.Runner() as runner:
        future = runner.get_loop().create_future()
        if chain in ("future", "wrapped-future"):
            future.set_exception(error)
        active = session(cancelled=future.result if chain == "future" else probe)
        rows = Rows(request().rows)
        borrowed = weakref.ref(rows)
        assert active.rank(request(rows=rows)).status == "failed"
    del rows
    gc.collect()
    assert borrowed() is None
    assert error.__traceback__ is prior


@pytest.mark.parametrize("scores", [[], [.5], [math.nan] * 4, [math.inf] * 4])
def test_bad_internal_block_never_yields_partial_evidence(monkeypatch, scores):
    from gpu_accelerated_face_detection import _ranking

    monkeypatch.setattr(_ranking, "_score_block", lambda *args: scores)
    outcome = session().rank(request())
    assert outcome.status == "failed" and not hasattr(outcome, "hits")


def test_late_pressure_keeps_the_prefix_and_retries_only_the_failed_range(monkeypatch):
    from gpu_accelerated_face_detection import _ranking

    actual = _ranking._score_block
    attempts = []
    pressure = MemoryError()

    def interrupted(candidates, start, stop, branches, check):
        attempts.append((start, stop))
        if (start, stop) == (2, 4):
            raise pressure
        return actual(candidates, start, stop, branches, check)

    monkeypatch.setattr(_ranking, "_score_block", interrupted)
    class Rows(dict):
        pass

    rows = Rows(request().rows)
    borrowed = weakref.ref(rows)
    result = session(block_size=2).rank(request(rows=rows))
    del rows
    gc.collect()
    assert borrowed() is None
    assert attempts == [(0, 2), (2, 4), (2, 3), (3, 4)]
    assert [m.observation for h in result.hits for m in h.matches] == ["b1", "b2", "c1", "d1"]


@pytest.mark.parametrize("index, access, error, status", [
    (2, 1, MemoryError, "ok"),
    (3, 3, MemoryError, "ok"),
    (3, 3, lambda: OSError(errno.ENOMEM, "private"), "ok"),
    (3, 3, lambda: OSError(0, "private", None, 1455), "ok"),
    (3, 1, MemoryError, "resource-limit"),
    (3, 3, lambda: OSError(errno.EIO, "private"), "failed"),
    (3, 3, CancelledError, "cancelled"),
])
def test_reduction_pressure_resumes_at_first_unfinished_face(monkeypatch, index, access, error, status):
    from gpu_accelerated_face_detection import _ranking

    sample = request()
    control = session(block_size=2).rank(sample)
    assert [m.observation for h in control.hits for m in h.matches] == ["b1", "b2", "c1", "d1"]
    actual = _ranking._score_block
    photo = GalleryRow.photo
    attempts = []
    faults = []
    released = []
    previous = None

    class Scores(list):
        pass

    def observe(candidates, start, stop, branches, check):
        nonlocal previous
        if previous is not None:
            released.append(previous() is None)
        attempts.append((start, stop))
        scores = Scores(actual(candidates, start, stop, branches, check))
        previous = weakref.ref(scores)
        if start <= index < stop and (not faults or status == "resource-limit"):
            target = candidates[index][1]
            reads = 0

            # Interrupt the real reducer before either write or between the two
            # writes (best score and supporting match), without exhausting RAM.
            def interrupt(row):
                nonlocal reads
                if row is target:
                    reads += 1
                    if reads == access:
                        faults.append((start, stop))
                        raise error()
                return photo.__get__(row)

            monkeypatch.setattr(GalleryRow, "photo", property(interrupt))
        return scores

    monkeypatch.setattr(_ranking, "_score_block", observe)
    result = session(block_size=2).rank(sample)
    assert faults and faults[0] == (2, 4)
    assert result.status == status
    assert all(released)
    if status == "ok":
        assert attempts == [(0, 2), (2, 4)] + [(i, i + 1) for i in range(index, 4)]
        assert result == control
    else:
        assert not hasattr(result, "hits")
        if status == "resource-limit":
            assert faults == [(2, 4), (3, 4)]
            assert attempts == [(0, 2), (2, 4), (3, 4)]
        else:
            assert attempts == [(0, 2), (2, 4)]


def test_cutoff_is_optional_and_applies_to_supporting_faces_individually():
    sample = request(rows={"b": row("B", -.4), "c": row("C", -.5), "b2": row("B", -.8)})
    unfiltered = session().rank(sample)
    assert [h.score for h in unfiltered.hits] == pytest.approx([-.4, -.5])
    assert len(unfiltered.hits[0].matches) == 2
    filtered = session(policy=replace(POLICY, thresholds=(("cutoff", -.5),))).rank(sample)
    assert [m.observation for h in filtered.hits for m in h.matches] == ["b", "c"]
    assert session().rank(request(rows={})).hits == ()
