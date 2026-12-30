"""G1 caller checks using synthetic RGB and a test-only numerical adapter."""

import math
import struct
from concurrent.futures import CancelledError
from dataclasses import FrozenInstanceError, replace

import pytest

from gpu_accelerated_face_detection._session import _Session
from gpu_accelerated_face_detection.analysis import (
    AnalyzeRequest, Description, Observation, Pair, Policy, Session, Space,
)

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


@pytest.mark.parametrize("changes", [
    {"profile": ""}, {"providers": ()}, {"operations": ("rank",)},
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
