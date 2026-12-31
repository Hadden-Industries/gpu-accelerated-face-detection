"""G1 caller checks using synthetic RGB and a test-only numerical adapter."""

import math
import struct
from asyncio import CancelledError as AsyncCancelledError
from collections import UserDict, UserString
from concurrent.futures import CancelledError
from dataclasses import FrozenInstanceError, replace

import pytest

from gpu_accelerated_face_detection import open_session
from gpu_accelerated_face_detection._session import _Session
from gpu_accelerated_face_detection.analysis import (
    AnalyzeRequest, Description, Observation, Pair, Policy, Session, Space,
)
from gpu_accelerated_face_detection.gallery import Query, RankRequest

PROFILE = Description(
    profile="fixture-1",
    detector="markers-1",
    preprocessing="upright-rgb8-1",
    weights=(
        ("detector", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        ("encoder", "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"),
    ),
    spaces=(Space(id="xy", dimension=2),),
    policy=Policy(id="cosine-1", weights=(("xy", 1.0),), thresholds=()),
    providers=("fixture",),
    operations=("analyze",),
)
ASSETS = {"detector": b"abc", "encoder": b"hello"}
RGB = bytes.fromhex("ff0000 010203 00ff00 0000ff 040506 ffffff")
REQUEST = AnalyzeRequest(
    token="t", profile="fixture-1", photo="B", width=3, height=2, rgb=RGB,
)


def _fixture_session(description, compute) -> Session:
    """Replace only the unavailable model loader, keeping real admission and validation."""
    return _Session(description, assets=ASSETS, load=lambda _: compute)


def test_reused_provider_failure_releases_caller_pixels():
    import gc
    import weakref

    error = MemoryError()

    def compute(*args):
        raise error

    active = _fixture_session(PROFILE, compute)
    pixels = memoryview(RGB)
    borrowed = weakref.ref(pixels)
    result = active.analyze(replace(REQUEST, rgb=pixels))
    assert (result.status, result.reason) == ("resource-limit", "analysis-memory")
    del pixels
    gc.collect()
    assert borrowed() is None


@pytest.mark.parametrize("field", ["token", "profile", "photo"])
def test_rejected_bindings_cannot_carry_pixels(field):
    """Keep good bindings while rejecting a buffer in any identity slot."""
    request = replace(REQUEST, **{field: RGB})
    expected = {"token": "t", "profile": "fixture-1", "photo": "B", field: ""}
    for session in (open_session(), _fixture_session(PROFILE, lambda *_: ((), ()))):
        result = session.analyze(request)
        assert result.status == "invalid-input"
        assert result.stage == "binding"
        assert {key: getattr(result, key) for key in expected} == expected
        assert repr(RGB) not in repr(request) + repr(result)


def test_opaque_bindings_round_trip_outside_diagnostics():
    """Opaque references may contain punctuation and non-ASCII text."""
    request = replace(REQUEST, token="private:Δ/1", photo="private B")
    session = _fixture_session(PROFILE, lambda *_: ((("private-key", B1),), ()))
    for result in (session.analyze(request), open_session().analyze(request)):
        assert result.token == request.token and result.photo == request.photo
        assert "private" not in repr(result) + repr(request)


def test_rgb_refuses_untrusted_exporters_without_borrowing():
    """No arbitrary Python buffer callback may execute during admission."""
    attempts = []

    class Exporter:
        def __buffer__(self, flags):
            attempts.append(flags)
            raise OSError("private path")

    released = memoryview(RGB)
    released.release()
    for rgb in (Exporter(), bytearray(RGB), released):
        result = open_session().analyze(replace(REQUEST, rgb=rgb))
        assert result.status == "invalid-input" and result.reason == "rgb-layout"
        assert result.stage == "rgb"
    assert not attempts


def test_rgb_acquisition_memory_failure(monkeypatch):
    """Simulate allocation failure without exhausting the machine."""
    def exhausted(request):
        raise MemoryError("private path")

    monkeypatch.setattr("gpu_accelerated_face_detection._session._pixels", exhausted)
    result = open_session().analyze(REQUEST)
    assert result.status == "resource-limit" and "private" not in repr(result)


@pytest.mark.parametrize("changes", [{"profile": "other"}, {"policy": "other"}, {}])
def test_inactive_rank_validates_known_profile_and_policy_without_reading_rows(changes):
    reads = []

    class Unreadable(UserDict):
        def __iter__(self):
            reads.append(True)
            raise AssertionError

    sample = RankRequest(
        token="t", profile=PROFILE.profile, revision="r", policy=PROFILE.policy.id,
        query=Query(observation="q", photo="A", vectors={}), rows=Unreadable(), limit=1,
    )
    result = _Session(PROFILE).rank(replace(sample, **changes))
    expected = ("invalid-input", "request-binding") if changes else ("unavailable", "rank-unavailable")
    assert (result.status, result.reason) == expected
    assert not reads


def test_discovery_and_missing_runtime():
    """An installed profile without a runtime must never report zero faces."""
    session: Session = _Session(PROFILE)
    description = session.describe()
    assert description.contract == "face-compute/1"
    assert description == replace(PROFILE, providers=(), operations=())
    with pytest.raises(FrozenInstanceError):
        description.policy.id = "new"
    result = session.analyze(REQUEST)
    assert (result.token, result.profile, result.photo) == ("t", "fixture-1", "B")
    assert result.status == "unavailable"
    assert result.reason == "runtime-unavailable"
    assert result.stage == "preflight"
    assert not hasattr(result, "observations")


def test_fp32_roundoff_and_five_landmarks_are_preserved():
    """The norm check permits small normalization error without rewriting evidence."""
    face = replace(
        B1, vectors={"xy": struct.pack("<ff", 0.999995, 0)},
        landmarks=((0.2, 0.5), (0.8, 0.5), (0.5, 1.0), (0.3, 1.4), (0.7, 1.4)),
    )
    session = _fixture_session(PROFILE, lambda *_: ((("b1", face),), ()))
    result = session.analyze(REQUEST)
    assert result.status == "ok" and result.observations == {"b1": face}


def test_load_exception_disables_analysis_without_leaking_detail():
    """A missing runtime cannot trigger a fallback even with valid assets."""
    def unavailable(verified):
        raise ImportError("private DLL path")

    session = _Session(PROFILE, assets=ASSETS, load=unavailable)
    assert session.describe().providers == ()
    result = session.analyze(REQUEST)
    assert result.status == "unavailable" and "private" not in repr(result)


@pytest.mark.parametrize("assets", [
    {}, {"detector": b"abc"}, {**ASSETS, "detector": b"abd"},
    {**ASSETS, "encoder": b"jello"},
    {**ASSETS, "extra": b"unknown"}, {**ASSETS, "encoder": bytearray(b"hello")},
])
def test_unapproved_bytes_never_reach_the_loader(assets):
    """Check all immutable assets before the first load, including the last digest."""
    loads = []
    session = _Session(PROFILE, assets=assets, load=loads.append)
    assert loads == []
    assert session.describe().operations == ()
    result = session.analyze(REQUEST)
    assert result.status == "unavailable" and result.reason == "assets-unavailable"
    assert result.stage == "assets"


def test_approved_bytes_are_loaded_once():
    """The reviewed bytes remain bound even if the caller changes its dictionary."""
    loads = []

    def load(verified):
        loads.append(verified)
        return lambda *_: ((), ())

    assets = dict(ASSETS)
    session = _Session(PROFILE, assets=assets, load=load)
    assets.clear()
    assert session.analyze(REQUEST).status == session.analyze(REQUEST).status == "ok"
    assert loads == [ASSETS]


@pytest.mark.parametrize(("error", "status"), [
    (CancelledError, "cancelled"), (MemoryError, "resource-limit"),
    (AsyncCancelledError, "cancelled"),
    (ImportError, "unavailable"),
    (FileNotFoundError, "unavailable"), (RuntimeError, "failed"),
])
@pytest.mark.parametrize("stage", ["profile", "assets", "load", "rgb", "analysis", "result"])
def test_failure_stages_preserve_recovery_options(error, status, stage, monkeypatch):
    """Translate setup and runtime errors without publishing a partial capability."""
    attempts = []

    def interrupt(where):
        attempts.append(where)
        if where == stage:
            raise error("private path")

    class Assets(UserDict):
        def __iter__(self):
            interrupt("assets")
            return super().__iter__()

    class Vectors(UserDict):
        def __iter__(self):
            interrupt("result")
            return super().__iter__()

    def compute(*args):
        interrupt("analysis")
        return (("b1", replace(B1, vectors=Vectors(B1.vectors))),), ()

    def load(verified):
        assert verified == ASSETS
        interrupt("load")
        return compute

    if stage in ("profile", "rgb"):
        target = "_validate_profile" if stage == "profile" else "_pixels"
        monkeypatch.setattr(
            f"gpu_accelerated_face_detection._session.{target}",
            lambda _: interrupt(stage),
        )
    session = _Session(PROFILE, assets=Assets(ASSETS), load=load)
    result = session.analyze(REQUEST)
    assert attempts[-1] == stage
    active = stage in ("rgb", "analysis", "result")
    assert session.describe().operations == (("analyze",) if active else ())
    if stage == "profile":
        assert session.describe().profile is None
    assert result.status == status and not hasattr(result, "observations")
    if stage == "load" and error is FileNotFoundError:
        assert result.reason == "dependency-unavailable"
    assert result.stage == stage
    assert 0 < len(result.reason) < 64 and "private" not in repr(result)
    if status == "cancelled":
        monkeypatch.undo()
        retry = _fixture_session(PROFILE, lambda *_: ((), ())).analyze(REQUEST)
        assert retry.status == "ok" and retry.token == REQUEST.token


@pytest.mark.parametrize(("error", "status"), [
    (CancelledError, "cancelled"), (MemoryError, "resource-limit"),
    (AsyncCancelledError, "cancelled"),
    (FileNotFoundError, "unavailable"), (RuntimeError, "failed"),
])
def test_failure_releases_pixels_without_exporting_diagnostics(error, status, caplog, capsys):
    """The trusted adapter may fail with details unsafe for the caller or logs."""
    received = []

    def interrupted(width, height, rgb):
        received.append(rgb)
        raise error("private path and pixels")

    result = _fixture_session(PROFILE, interrupted).analyze(REQUEST)
    assert (result.token, result.profile, result.photo) == ("t", "fixture-1", "B")
    assert result.status == status and not hasattr(result, "observations")
    assert 0 < len(result.reason) < 64 and "private" not in repr(result)
    assert not caplog.records and capsys.readouterr() == ("", "")
    with pytest.raises(ValueError):
        received[0].tobytes()


def test_process_interrupt_propagates():
    """A process interruption is outside the adapter cancellation contract."""
    def interrupt(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _fixture_session(PROFILE, interrupt).analyze(REQUEST)


@pytest.mark.parametrize("changes", [
    {"profile": ""}, {"providers": ()}, {"operations": ("rank",)},
    {"operations": (UserString("analyze"),)}, {"providers": (UserString("fixture"),)},
    {"spaces": (Space(id="xy", dimension=2, layout=UserString("fp32-le")),)},
    {"weights": (("encoder", "not-a-digest"),)},
    {"spaces": PROFILE.spaces * 2}, {"spaces": (Space(id="xy", dimension=0),)},
    {"spaces": (Space(id="xy", dimension=2, layout="fp16"),)},
    {"spaces": list(PROFILE.spaces)},
    {"policy": replace(PROFILE.policy, weights=(("xy", 0.9),))},
    {"policy": replace(PROFILE.policy, weights=(("other", 1.0),))},
    {"policy": replace(PROFILE.policy, thresholds=(("reject", math.nan),))},
])
def test_cannot_bind_inconsistent_profile(changes):
    """Discovery must match the one callable operation and immutable vector layout."""
    with pytest.raises(ValueError):
        _fixture_session(replace(PROFILE, **changes), lambda *_: ((), ()))


def test_wrong_contract_is_not_admitted():
    """A foreign contract cannot use the installed adapter."""
    foreign = replace(PROFILE)
    object.__setattr__(foreign, "contract", "face-compute/2")
    with pytest.raises(ValueError):
        _fixture_session(foreign, lambda *_: ((), ()))


# Fixture-only unit vectors. Dotting against [1, 0] reads the first component.
B1 = Observation(
    box=(0.0, 0.0, 1.0, 2.0), score=0.9, tier="clear",
    vectors={"xy": struct.pack("<ff", 0.94, math.sqrt(1 - 0.94**2))}, missing={},
)
B2 = replace(
    B1, box=(1.0, 0.0, 2.0, 2.0),
    vectors={"xy": struct.pack("<ff", 0.93, math.sqrt(1 - 0.93**2))},
)
B3 = replace(B1, box=(2.0, 0.0, 3.0, 2.0), vectors={}, missing={"xy": "occluded"})
REPEAT = Pair(first="b1", second="b2", kind="possible-repeat")
DISTINCT = Pair(first="b3", second="b1", kind="distinct")


def test_truncated_adapter_mapping_cannot_hide_undeclared_payload():
    class Truncated(UserDict):
        def __iter__(self):
            yield "xy"

    face = replace(B1, vectors=Truncated(B1.vectors, undeclared=b"bad"))
    session = _fixture_session(PROFILE, lambda *_: ((("b1", face),), ()))
    result = session.analyze(REQUEST)
    assert result.status == "failed"
    assert (result.stage, result.reason) == ("result", "invalid-result")


class RepeatingKeys(UserDict):
    """A mapping with valid values but ambiguous iteration."""

    def __iter__(self):
        yield from self.data
        yield from self.data


@pytest.mark.parametrize("assets", [
    RepeatingKeys(ASSETS), {UserString("detector"): b"abc", "encoder": b"hello"},
])
def test_asset_snapshot_requires_unique_string_keys(assets):
    """Never collapse repeated or mutable names into a valid asset manifest."""
    loads = []
    session = _Session(PROFILE, assets=assets, load=loads.append)
    assert not loads and session.analyze(REQUEST).status == "unavailable"


@pytest.mark.parametrize("batch", [[(), ()], iter(((), ())), ((["b1", B1],), ())])
def test_malformed_batches_cannot_report_success(batch):
    """Only a well-formed adapter response can establish an empty photo."""
    result = _fixture_session(PROFILE, lambda *_: batch).analyze(REQUEST)
    assert result.status == "failed" and result.reason == "invalid-result"
    assert result.stage == "result"


def test_equal_horizontal_landmarks_and_explicit_missing_evidence():
    """Equal x coordinates do not imply reversal, even for an unusable crop."""
    face = replace(
        B3, tier="unusable", missing={"xy": "low-quality"},
        landmarks=((2.5, 0), (2.5, 1), (2.4, 1), (2.1, 1), (2.1, 2)),
    )
    result = _fixture_session(PROFILE, lambda *_: ((("b3", face),), ())).analyze(REQUEST)
    assert result.status == "ok" and result.observations == {"b3": face}


def test_each_space_keeps_its_own_detached_outcome():
    """A missing secondary space does not invalidate a good primary vector."""
    profile = replace(PROFILE, spaces=(*PROFILE.spaces, Space(id="other", dimension=3)))
    face = replace(B1, tier="weak", vectors=UserDict(B1.vectors), missing={"other": "unaligned"})
    result = _fixture_session(profile, lambda *_: ((("b1", face),), ())).analyze(REQUEST)
    face.vectors.clear()
    face.missing.clear()
    assert result.status == "ok"
    assert result.observations["b1"].vectors == B1.vectors
    assert result.observations["b1"].missing == {"other": "unaligned"}


def test_reflections_keep_their_keys_and_own_evidence():
    """C1 reversed detections include an unusable crop and two similar vectors."""
    rows = (("b3", B3), ("b2", B2), ("b1", replace(B1, vectors=dict(B1.vectors))))
    session = _fixture_session(PROFILE, lambda *_: (rows, (REPEAT, DISTINCT)))
    for token in ("t", "other"):
        result = session.analyze(replace(REQUEST, token=token))
        assert result.status == "ok" and result.token == token and result.photo == "B"
        assert result.observations == {"b1": B1, "b2": B2, "b3": B3}
        assert result.pairs == (REPEAT, DISTINCT)
        scores = {
            key: struct.unpack("<ff", face.vectors["xy"])[0]
            for key, face in result.observations.items() if face.vectors
        }
        assert scores == pytest.approx({"b1": 0.94, "b2": 0.93}, abs=1e-7)
        with pytest.raises(TypeError):
            result.observations["b1"].vectors["xy"] = b""


@pytest.mark.parametrize("changes", [
    {"box": (0, 0, 4, 2)}, {"box": (1, 0, 1, 2)}, {"box": (0, math.nan, 2, 2)},
    {"score": math.inf}, {"landmarks": ((1, 1),)}, {"landmarks": ((math.nan, 0),) * 5},
    {"landmarks": ((0.8, 0.5), (0.2, 0.5), (0.5, 1), (0.3, 1.4), (0.7, 1.4))},
    {"landmarks": ((0.2, 0.5), (0.8, 0.5), (0.5, 1), (0.7, 1.4), (0.3, 1.4))},
    {"tier": "C:/private/path"}, {"tier": "private"}, {"tier": UserString("clear")},
    {"vectors": {}, "missing": {"xy": "private"}},
    {"vectors": RepeatingKeys(B1.vectors)},
    {"vectors": {}, "missing": RepeatingKeys(B3.missing)},
    {"vectors": {UserString("xy"): B1.vectors["xy"]}},
    {"vectors": {}, "missing": {UserString("xy"): "occluded"}},
    {"vectors": {}}, {"missing": {"xy": "occluded"}}, {"vectors": {"other": b""}},
    {"vectors": {}, "missing": {"xy": "C:/private/path"}},
    {"vectors": {}, "missing": {"xy": "x" * 1000}},
    {"vectors": [("xy", b""), ("xy", B1.vectors["xy"])]},
    {"vectors": {"xy": struct.pack("<f", 1)}},
    {"vectors": {"xy": struct.pack("<ff", math.nan, 1)}},
    {"vectors": {"xy": struct.pack("<ff", math.inf, 0)}},
    {"vectors": {"xy": struct.pack("<ff", 0, 0)}},
    {"vectors": {"xy": struct.pack("<ff", 1.00002, 0)}},
    {"vectors": {"xy": struct.pack(">ff", 1, 0)}},
])
def test_bad_second_face_refuses_the_whole_result(changes):
    """C4 keeps a valid prefix from being mistaken for a complete analysis."""
    rows = (("b1", B1), ("b2", replace(B2, **changes)))
    result = _fixture_session(PROFILE, lambda *_: (rows, ())).analyze(REQUEST)
    assert result.status == "failed" and result.reason == "invalid-result"
    assert not hasattr(result, "observations")


@pytest.mark.parametrize(("keys", "pairs"), [
    (("b1", "b1"), ()), (("b1", ""), ()), (("b1", "b2"), (DISTINCT,)),
    (("b1", "b2"), (replace(REPEAT, second="b1"),)),
    (("b1", "b2"), (replace(REPEAT, kind="confirmed"),)),
    (("b1", "b2"), (replace(REPEAT, kind=UserString("possible-repeat")),)),
    (("b1", "b2"), (replace(REPEAT, first=UserString("b1")),)),
    (("b1", "b2"), (replace(REPEAT, second=UserString("b2")),)),
    (("b1", "b2"), (REPEAT, replace(REPEAT, first="b2", second="b1"))),
])
def test_ambiguous_keys_and_pairs_are_atomic_failures(keys, pairs):
    """Never collapse duplicate keys or accept unbound or contradictory hints."""
    rows = ((keys[0], B1), (keys[1], B2))
    result = _fixture_session(PROFILE, lambda *_: (rows, pairs)).analyze(REQUEST)
    assert result.status == "failed" and not hasattr(result, "observations")


def test_empty_analysis_borrows_upright_rgb_and_releases_it():
    """Corner markers distinguish channel swaps and a second rotation."""
    received = []

    def negative(width, height, rgb):
        assert (width, height) == (3, 2)
        assert rgb.readonly
        assert rgb[:3] == b"\xff\0\0" and rgb[6:9] == b"\0\xff\0"
        assert rgb[9:12] == b"\0\0\xff" and rgb[-3:] == b"\xff\xff\xff"
        received.append(rgb)
        return (), ()

    session: Session = _fixture_session(PROFILE, negative)
    assert session.describe() == PROFILE
    pixels = memoryview(RGB)
    result = session.analyze(replace(REQUEST, photo="N", rgb=pixels))
    assert (result.token, result.profile, result.photo) == ("t", "fixture-1", "N")
    assert result.operation == "analyze" and result.status == "ok"
    assert result.observations == {} and result.pairs == ()
    assert pixels.nbytes == 18
    with pytest.raises(ValueError):
        received[0].tobytes()


@pytest.mark.parametrize("changes", [
    {"width": 0}, {"height": -1}, {"width": 3.0}, {"height": True},
    {"rgb": RGB[:-1]}, {"rgb": RGB + b"!"}, {"rgb": memoryview(RGB * 2)[::2]},
    {"rgb": memoryview(RGB).cast("H")}, {"profile": "other"},
    {"token": ""}, {"photo": ""},
])
def test_refuse_before_inference(changes):
    """C4 refuses malformed requests even with an available adapter."""
    calls = []
    session = _fixture_session(PROFILE, lambda *args: calls.append(args))
    request = replace(REQUEST, **changes)
    result = session.analyze(request)
    assert calls == []
    assert (result.token, result.photo, result.profile) == (
        request.token, request.photo, request.profile,
    )
    assert result.status == "invalid-input"
    assert not hasattr(result, "observations")
