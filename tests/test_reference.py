"""Exercise the private OpenCV reference through G1 with model-free doubles."""

from concurrent.futures import CancelledError
from dataclasses import replace
import errno
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
import pytest

from gpu_accelerated_face_detection import analysis, open_session
from gpu_accelerated_face_detection._session import _Session
from gpu_accelerated_face_detection.analysis import AnalyzeRequest, Description, Policy, Space


ASSETS = {"fixture": b"abc"}
REQUEST = AnalyzeRequest(
    token="first", profile="reference-test", photo="B", width=120, height=112,
    rgb=b"\xff\0\0" + bytes(3 * (120 * 112 - 2)) + b"\0\0\xff",
)
FACE = [10, 5, 90, 100, 30, 40, 70, 40, 50, 60, 35, 80, 65, 80, .875]


class Detector:
    """Supply scripted YuNet rows and capture input dimensions and corners."""

    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def setInputSize(self, size):
        self.size = size

    def detect(self, image):
        assert self.size == image.shape[1::-1]
        self.calls.append((self.size, image[0, 0].tolist(), image[-1, -1].tolist()))
        rows = next(self.outputs)
        return 1, np.array(rows, np.float32) if rows else None


class Encoder:
    """Stand in for the unavailable SFace object, retaining only probe values."""

    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.aligned = []
        self.edges = []

    def alignCrop(self, image, face):
        assert face.dtype == np.float32 and face.shape == (1, 15)
        self.aligned.append((image.shape, face[0].tolist()))
        return image[:112, :112].copy()

    def feature(self, crop):
        self.edges.append((crop[0, 0].tolist(), crop[0, -1].tolist()))
        return np.array([next(self.outputs)], np.float32)


def session(detector, encoder, check=lambda: None, *, dimension=2, **settings):
    """Use only the approved synthetic asset bytes and a single space."""
    from gpu_accelerated_face_detection._reference import Reference
    profile = Description(
        profile=REQUEST.profile, detector="fixture", preprocessing="fixture-bgr",
        weights=(("fixture", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),),
        spaces=(Space(id="xy", dimension=dimension),),
        policy=Policy(id="test", weights=(("xy", 1.0),), thresholds=()),
        providers=("fixture",), operations=("analyze", "reembed"),
        reference=analysis.ReferenceSettings(**settings),
    )
    return _Session(profile, assets=ASSETS, load=lambda _: Reference(profile, detector, encoder, check))


@pytest.mark.parametrize("source", ["detect", "probe", "truth"])
def test_reused_signal_cannot_hold_detector_frame(source):
    import gc
    import weakref

    frames = []
    error = CancelledError()

    class Interrupted(Detector):
        def detect(self, image):
            frames.append(weakref.ref(image))
            if source == "detect" and len(frames) == 1:
                raise error
            return 1, None

    class Result:
        def __bool__(self):
            raise error

    def probe():
        if len(frames) == 1:
            if source == "probe":
                raise error
            if source == "truth":
                return Result()

    active = session(Interrupted(), Encoder(), probe)
    assert active.analyze(REQUEST).status == "cancelled"
    gc.collect()
    assert frames[0]() is None
    assert error.__traceback__ is None
    source = None
    assert active.analyze(REQUEST).status == "ok"


def review_row(x=500, y=300, side=200, *, scale=1, missing=False, score=.8, shift=0):
    """Script centred upright boxes, projecting pixel centres independently."""
    points = [(x+shift+u, y+v) for u, v in ((-32, -25), (32, -25), (0, 0), (-22, 30), (22, 30))]
    return [(x-side/2)*scale, (y-side/2)*scale, side*scale, side*scale,
            *([math.nan]*10 if missing else [(a+.5)*scale-.5 for point in points for a in point]), score]


def review_reference(detector, check=lambda: None):
    return session(detector, Encoder(*([[1, 0]]*16)), check, tiles=True,
                   minimum_iou=.7, point_tolerance=.08)._reference


@pytest.fixture
def presence(monkeypatch):
    """Run real preprocessing with scripted outputs and synthetic checkpoint bytes."""
    from hashlib import sha256
    from gpu_accelerated_face_detection import review

    models = review.ValidationModels(mesh=bytes(1242398), blaze=bytes(229714))
    monkeypatch.setattr(review, "_MESH_SHA256", sha256(models.mesh).hexdigest())
    monkeypatch.setattr(review, "_BLAZE_SHA256", sha256(models.blaze).hexdigest())
    loaded, blobs, outputs = [], [], []

    class Net:
        def setPreferableBackend(self, backend):
            self.backend = backend

        def setPreferableTarget(self, target):
            self.target = target

        def setInput(self, blob):
            assert self.backend == cv2.dnn.DNN_BACKEND_OPENCV
            assert self.target == cv2.dnn.DNN_TARGET_CPU
            blobs.append(blob)

        def forward(self, names):
            assert names == self.names
            return outputs.pop(0)

    def load(buffer):
        assert buffer.dtype == np.uint8
        loaded.append(buffer.base)
        net = Net()
        net.names = (("conv2d_21", "conv2d_31") if buffer.base is models.mesh
                     else ("regressors", "classificators") if buffer.base is models.blaze
                     else ("reshaped_regressor_face_4", "reshaped_classifier_face_4"))
        return net

    monkeypatch.setattr(cv2.dnn, "readNetFromTFLite", load)
    return models, loaded, blobs, outputs


def mesh_result(logit):
    return np.zeros((1, 1404, 1, 1), np.float32), np.full((1, 1, 1, 1), logit, np.float32)


def blaze_result(index=0, xy=(0, 0), size=(40, 40), logit=0):
    coords = np.zeros((1, 896, 16), np.float32)
    scores = np.zeros((1, 896, 1), np.float32)
    coords[0, index, :4] = *xy, *size
    scores[0, index] = logit
    return coords, scores


@pytest.fixture
def extended_presence(presence, monkeypatch):
    from hashlib import sha256
    from gpu_accelerated_face_detection import review

    models, loaded, blobs, outputs = presence
    models = replace(models, full_range=bytes(1083786))
    monkeypatch.setattr(review, "_FULL_RANGE_SHA256", sha256(models.full_range).hexdigest())
    return models, loaded, blobs, outputs


def full_result(logit=-4, ears=(0, 0, 0, 0)):
    """Cell (24, 24) centres on (98, 98). A stronger corner row is off target."""
    coords = np.zeros((1, 2304, 16), np.float32)
    scores = np.full((1, 2304, 1), -10, np.float32)
    coords[0, 0, 2:4] = 64
    scores[0, 0] = 20
    coords[0, 1176, :4] = -2, -2, 64, 64
    coords[0, 1176, 12:] = ears
    scores[0, 1176] = logit
    return coords, scores


def test_presence_checks_optional_bytes_before_any_load(extended_presence):
    models, loaded, _, _ = extended_presence
    assert repr(models) == "ValidationModels()"
    for bad in (b"", bytearray(models.full_range), b"x"+models.full_range[1:]):
        with pytest.raises(ValueError):
            review_single_pass(validation=replace(models, full_range=bad))
    assert not loaded
    assert not review_single_pass(validation=models).validation
    assert loaded == [models.mesh, models.blaze, models.full_range]


@pytest.mark.parametrize("last, expected", [(-3, "rejected"), (-2.9, "inconclusive")])
def test_presence_small_exact_boundary_and_final_mirror(extended_presence, last, expected):
    from gpu_accelerated_face_detection import review

    models, _, blobs, outputs = extended_presence
    below = review_row(16, side=32)
    below[0] = 2.**-60
    reference = session(Detector([below, review_row(500, side=32)]), Encoder(*([[1, 0]]*4)), tiles=False)._reference
    outputs.extend([mesh_result(-3), blaze_result(), blaze_result()]*2 + [full_result()]*3 + [full_result(last)])
    rgb = np.zeros((800, 1280, 3), np.uint8)
    rgb[:, :500, 0] = 255
    result = review.inspect_frame(reference, 1280, 800, memoryview(rgb.reshape(-1)), validation=models)
    assert result.observations["0"].box == (2.**-60, 284, 32, 316)
    assert result.validation == {"0": "inconclusive", "1": expected}
    assert ("1" in result.visible) == (expected != "rejected")
    assert not outputs and blobs[-2].shape == (1, 3, 192, 192)
    assert blobs[-2][0, :, 0, 0].tolist() == [1, -1, -1]
    np.testing.assert_array_equal(blobs[-1], blobs[-2][:, :, :, ::-1])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("opposite, own, expected", [
    (False, -.01, "rejected"), (True, -.01, "retained"), (False, 0, "retained"),
])
def test_presence_same_parent_ear_requires_same_side_and_no_own_support(
        extended_presence, reverse, opposite, own, expected):
    models, _, _, outputs = extended_presence
    rows = [review_row(500, side=192), review_row(620, side=80)]
    meshes = [mesh_result(3), mesh_result(1)]
    if reverse:
        rows.reverse()
        meshes.reverse()
    # At scales 2.5 and 3, offsets from centre of 48 and 40 both project to x=620.
    ears = (0, 0, 38, -2) if opposite else (38, -2, 0, 0)
    outputs.extend(meshes + [full_result(1, (46, -2, 0, 0)), full_result(1, ears)]
                   + [full_result()]*3 + [full_result(own)])
    result = review_single_pass(*rows, validation=models)
    parent, target = ("1", "0") if reverse else ("0", "1")
    assert result.validation == {parent: "retained", target: expected}
    assert result.observations[target].box == (580, 260, 660, 340)
    assert (target in result.visible) == (expected == "retained")
    assert bool(result.observations[target].vectors) == (expected == "retained")


def test_presence_shares_parent_and_combines_small_and_ear_checks(extended_presence):
    models, _, _, outputs = extended_presence
    # Each target overlaps exactly 25% of its area. The first target has
    # enough support for the small rule alone but too little for an ear.
    rows = [review_row(500, side=192), review_row(616, side=80), review_row(384, side=80)]
    outputs.extend([mesh_result(3), mesh_result(-1), blaze_result(), blaze_result(), mesh_result(1),
                    full_result(1, (46, -2, -50, -2)), full_result(1, (38, -2, -42, -2))]
                   + [full_result(-1)]*8)
    result = review_single_pass(*rows, validation=models)
    assert result.validation == {"0": "retained", "1": "rejected", "2": "rejected"}
    assert not outputs


def test_presence_never_combines_ear_views_across_parents(extended_presence):
    models, _, _, outputs = extended_presence
    rows = [review_row(500, side=192), review_row(740, side=192), review_row(620, side=80)]
    # Each parent places its first ear at x=620 but falls below 0.6 on one view.
    outputs.extend([mesh_result(3), mesh_result(3), mesh_result(1),
                    full_result(1, (46, -2, 0, 0)), full_result(.4, (38, -2, 0, 0)),
                    full_result(.4, (-50, -2, 0, 0)), full_result(1, (-42, -2, 0, 0))])
    result = review_single_pass(*rows, validation=models)
    assert result.validation == dict.fromkeys(("0", "1", "2"), "retained")
    assert not outputs


@pytest.mark.parametrize("x, ear, expected", [
    (615, 620, "retained"), (625, 665, "retained"), (705, 665, "rejected"),
])
def test_presence_ear_overlap_and_half_open_edges(extended_presence, x, ear, expected):
    models, _, _, outputs = extended_presence
    # At x=615 overlap exceeds 25%, at 625 the ear touches the exclusive
    # right edge, at 705 the inclusive left edge. A later tied row misses.
    rows = [review_row(500, side=192), review_row(x, side=80)]
    outputs.extend([mesh_result(3), mesh_result(1)])
    for offset in ((46, 38) if ear == 620 else (64, 53)):
        coords, scores = full_result(1, (offset, -2, 0, 0))
        coords[0, 1177, :4] = -6, -2, 64, 64
        scores[0, 1177] = 1
        outputs.append((coords, scores))
    outputs.extend([full_result()]*4)
    result = review_single_pass(*rows, validation=models)
    assert result.validation == {"0": "retained", "1": expected}


@pytest.mark.parametrize("second, expected", [(.69, "rejected"), (.70, "retained")])
def test_presence_short_range_second_crop_can_protect_small_box(extended_presence, second, expected):
    models, _, _, outputs = extended_presence
    outputs.extend([mesh_result(-3), blaze_result(0, (60, 60), logit=.5),
                    blaze_result(0, (60, 60), logit=second)] + [full_result()]*4)
    result = review_single_pass(review_row(side=80), validation=models)
    assert result.validation == {"0": expected}


@pytest.mark.parametrize("fault", ["shape", "nan", "dtype", "cancel"])
def test_presence_late_full_range_failure_prevents_all_recognition(extended_presence, fault):
    from gpu_accelerated_face_detection import review

    models, _, _, outputs = extended_presence
    coords, logits = full_result()
    if fault == "shape":
        coords = coords.reshape(1, -1)
    elif fault == "nan":
        coords[0, -1, -1] = np.nan
    elif fault == "dtype":
        logits = logits.astype(np.float64)
    outputs.extend([mesh_result(1), mesh_result(-1), blaze_result(), blaze_result()]
                   + [full_result()]*3 + [(coords, logits)])

    def check():
        if fault == "cancel" and not outputs:
            raise CancelledError

    encoder = Encoder(*([[1, 0]]*4))
    reference = session(Detector([review_row(300), review_row(900)]), encoder, check, tiles=False)._reference
    with pytest.raises(CancelledError if fault == "cancel" else ValueError):
        review.inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)), validation=models)
    assert not outputs and not encoder.aligned and not encoder.edges


def test_presence_checks_both_assets_before_loading_or_detecting(presence):
    from gpu_accelerated_face_detection import review

    models, loaded, _, _ = presence
    detector = Detector([])
    reference = review_reference(detector)
    for bad in (False, replace(models, mesh=bytearray(models.mesh)), replace(models, blaze=b""),
                replace(models, mesh=b"x"+models.mesh[1:]), replace(models, blaze=b"x"+models.blaze[1:])):
        with pytest.raises(ValueError):
            review.inspect_frame(reference, 120, 112, memoryview(REQUEST.rgb), validation=bad)
    assert not loaded and not detector.calls
    result = review.inspect_frame(reference, 120, 112, memoryview(REQUEST.rgb), validation=models)
    assert loaded == [models.mesh, models.blaze] and result.validation == {}


@pytest.mark.parametrize("percent", [70, 60])
def test_presence_rejected_bridge_never_aligns_or_claims_neighbours(presence, percent):
    from gpu_accelerated_face_detection import review

    models, loaded, blobs, outputs = presence
    rows = [review_row(x, side=256, score=score) for x, score in
            ((440, .9), (450, .8), (500, .99), (560, .85))]
    baseline = review_single_pass(*rows)
    assert len(baseline.visible) == 1 and not baseline.validation
    encoder = Encoder(*([[1, 0]]*6))
    reference = session(Detector(rows), encoder, tiles=False)._reference
    outputs.extend([mesh_result(-2), mesh_result(-2), mesh_result(-3), blaze_result(),
                    blaze_result(), mesh_result(-2)])
    result = review.inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)),
                                  validation=models, overlap_percent=percent)
    assert result.overlap_percent == percent
    assert loaded == [models.mesh, models.blaze] and len(blobs) == 6
    assert len(encoder.edges) == 6 and [row[0] for _, row in encoder.aligned] == [312, 322, 432]
    assert result.validation == {"0": "retained", "1": "retained", "2": "rejected", "3": "retained"}
    assert result.sources == baseline.sources
    assert result.observations["2"] == replace(baseline.observations["2"], tier="unusable",
                                               vectors={}, cues=None, missing={"xy": "unavailable"})
    assert result.suppressed == {"1": "0"} and list(result.visible) == ["0", "3"]
    revised = result.keep_separate("0", "1").keep_separate("0", "2")
    assert list(revised.visible) == ["0", "1", "3"] and revised.validation == result.validation
    with pytest.raises(TypeError):
        revised.validation["2"] = "retained"


@pytest.mark.parametrize("side,index,xy,size,logit,expected", [
    # Last repeat of stride-8 cell (1, 2) and stride-16 cell (2, 1).
    (256, 67, (52, 44), (30, 140), .406, "retained"),
    (256, 577, (24, 40), (30, 140), .406, "retained"),
    (256, 577, (54, 40), (30, 140), .406, "rejected"),
    (256, 577, (24, 40), (29, 140), .406, "rejected"),
    (256, 577, (24, 40), (30, 141), .406, "rejected"),
    (256, 577, (24, 40), (30, 140), .405, "rejected"),
    (255, 577, (24, 40), (30, 140), .405, "inconclusive"),
])
def test_presence_blaze_support(side, index, xy, size, logit, expected, presence):
    from gpu_accelerated_face_detection import review

    models, _, blobs, outputs = presence
    outputs.extend([mesh_result(-2.001), blaze_result(index, xy, size, logit), blaze_result()])
    reference = review_reference(Detector([review_row(side=side)]))
    result = review.inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)), validation=models)
    assert result.validation == {"0": expected}
    assert bool(result.observations["0"].vectors) == (expected != "rejected")
    assert len(blobs) == (2 if expected == "retained" else 3)


def test_presence_short_side_uses_exact_published_edges(presence):
    from gpu_accelerated_face_detection import review

    models, _, _, outputs = presence
    outputs.extend([mesh_result(-3), blaze_result(), blaze_result()]*2)
    first = review_row(128, side=256)
    second = first.copy()
    second[0] = 2.**-60
    reference = session(Detector([first, second]), Encoder([1, 0], [1, 0]), tiles=False)._reference
    result = review.inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)), validation=models)
    assert result.observations["1"].box == (2.**-60, 172, 256, 428)
    assert result.validation == {"0": "rejected", "1": "inconclusive"}


def test_presence_upright_crop_scales_channels_and_second_chance(presence):
    from gpu_accelerated_face_detection import review

    models, _, blobs, outputs = presence
    outputs.extend([mesh_result(-3), blaze_result(), blaze_result(0, (60, 60), (23, 105), 1)])
    reference = review_reference(Detector([review_row(200, 300, 256)]))
    rgb = np.zeros((800, 1280, 3), np.uint8)
    rgb[:, :, 0] = 255
    rgb[108:110, 8:10, 1] = 255
    rgb[45, 0, 2] = rgb[46, 0, 2] = 255
    result = review.inspect_frame(reference, 1280, 800, memoryview(rgb.reshape(-1)), validation=models)
    assert result.validation == {"0": "retained"}
    assert [b.shape for b in blobs] == [(1, 3, n, n) for n in (192, 128, 128)]
    assert [b[0, :, 0, 0].tolist() for b in blobs] == [[1, 1, 0], [1, 1, -1], [1, -1, 1]]


@pytest.mark.parametrize("fault", ["shape", "nan", "dtype", "cancel"])
def test_presence_aborts_before_recognition(presence, fault):
    from gpu_accelerated_face_detection import review

    models, _, blobs, outputs = presence
    mesh, blaze = mesh_result(-3), blaze_result()
    if fault == "shape":
        mesh = mesh[0].reshape(1, -1), mesh[1]
    elif fault == "nan":
        blaze[0][0, 895, 15] = np.nan
    elif fault == "dtype":
        blaze = blaze[0], blaze[1].astype(np.float64)
    outputs.extend([mesh, blaze])

    def check():
        if fault == "cancel" and len(outputs) == 1:
            raise CancelledError

    reference = review_reference(Detector([review_row()]), check)
    with pytest.raises(CancelledError if fault == "cancel" else ValueError):
        review.inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)), validation=models)
    assert not reference.encoder.aligned and len(blobs) == (1 if fault in ("shape", "cancel") else 2)


@pytest.mark.parametrize("fault", ["nan", "cancel", None])
def test_presence_finishes_frame_before_recognition(presence, fault):
    from gpu_accelerated_face_detection import review

    models, _, blobs, outputs = presence
    outputs.extend([mesh_result(-2), mesh_result(np.nan if fault == "nan" else -2)])

    def check():
        if fault == "cancel" and not outputs:
            raise CancelledError

    encoder = Encoder(*([[1, 0]]*4))
    reference = session(Detector([review_row(300), review_row(900)]), encoder, check, tiles=False)._reference
    pixels = memoryview(bytes(1280*800*3))
    if fault:
        with pytest.raises(CancelledError if fault == "cancel" else ValueError):
            review.inspect_frame(reference, 1280, 800, pixels, validation=models)
        assert not encoder.aligned and not encoder.edges
    else:
        result = review.inspect_frame(reference, 1280, 800, pixels, validation=models)
        assert list(result.validation.items()) == [("0", "retained"), ("1", "retained")]
        assert [(k, v.box[0]) for k, v in result.observations.items()] == [("0", 200), ("1", 800)]
        assert [row[0] for _, row in encoder.aligned] == [200, 800] and len(encoder.edges) == 4
    assert len(blobs) == 2 and not outputs


def quality_face(**changes):
    cues = analysis.QualityCues(eye_distance=32, roll_degrees=-15, mean_luma=50, laplacian_variance=80)
    return replace(analysis.Observation(
        box=(10, 5, 74, 90), landmarks=((25, 30), (57, 30), (41, 45), (29, 65), (53, 65)),
        score=.8, tier="uncertain", cues=cues, vectors={}, missing={"xy": "unavailable"},
    ), **changes)


@pytest.mark.parametrize("tier", ["clear", "weak", "uncertain", "unusable"])
def test_review_quality_boundaries_and_detachment(tier):
    from dataclasses import FrozenInstanceError
    from gpu_accelerated_face_detection.review import assess_quality

    face = quality_face(tier=tier)
    summary = assess_quality(face)
    assert (summary.short_side, summary.score, summary.flags) == (64, .8, ())
    assert summary.cues == face.cues and summary.cues is not face.cues
    assert face == quality_face(tier=tier)
    with pytest.raises(FrozenInstanceError):
        summary.flags = ()
    upper = replace(face.cues, roll_degrees=15, mean_luma=210)
    assert assess_quality(replace(face, cues=upper)).flags == ()


def test_review_quality_independent_cautions_without_vector_access(monkeypatch):
    from gpu_accelerated_face_detection import _session
    from gpu_accelerated_face_detection.review import assess_quality

    def unexpected(*args):
        pytest.fail("Quality review must not validate evidence mappings")

    monkeypatch.setattr(_session, "_vectors", unexpected)
    monkeypatch.setattr(_session, "_snapshot", unexpected)
    face = quality_face(box=(0, 5, 80, 68), score=.79)
    cues = analysis.QualityCues(eye_distance=31, roll_degrees=-16, mean_luma=49, laplacian_variance=79)
    assert assess_quality(replace(face, cues=cues)).flags == (
        "small-face", "small-eye-distance", "high-roll", "dark", "low-detail", "weak-detection",
    )
    bright = replace(face.cues, mean_luma=211, roll_degrees=16)
    assert assess_quality(quality_face(cues=bright)).flags == ("high-roll", "bright")
    for points in (face.landmarks, None):
        summary = assess_quality(replace(face, landmarks=points, cues=None))
        assert summary.cues is None
        assert summary.flags == ("small-face", "missing-cues", "weak-detection")


@pytest.mark.parametrize("changes", [
    {"box": (0, 0, math.inf, 80)}, {"box": (5, 0, 5, 80)}, {"landmarks": None},
    {"score": math.nan}, {"score": "private"}, {"score": 1.1}, {"cues": "private"},
    {"box": (False, 0, 64, 64)}, {"score": 10**400},
    *({"cues": replace(quality_face().cues, **{name: value})} for name, value in (
        ("eye_distance", 0), ("roll_degrees", 91), ("mean_luma", 256),
        ("laplacian_variance", -1), ("mean_luma", math.nan), ("eye_distance", "private"),
    )),
])
def test_review_quality_rejects_invalid_measurements(changes):
    from gpu_accelerated_face_detection.review import assess_quality

    with pytest.raises(ValueError):
        assess_quality(quality_face(**changes))


OVERLAP = "greedy-overlap-over-60-percent-of-smaller-box"
OVERLAP_70 = "greedy-overlap-over-70-percent-of-smaller-box"


def review_single_pass(*rows, **options):
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector(rows)
    reference = session(detector, Encoder(*([[1, 0]]*(2*len(rows)))), tiles=False)._reference
    result = inspect_frame(reference, 1280, 800, memoryview(bytes(1280*800*3)), **options)
    assert len(detector.calls) == 1
    return result


@pytest.mark.parametrize("percent", [True, False, 60., 70., "60", None, 59, 65, 71, type("Int", (int,), {})(60)])
def test_review_rejects_invalid_overlap_before_processing(percent, presence, monkeypatch):
    from gpu_accelerated_face_detection import review

    models, loaded, blobs, _ = presence
    detector = Detector([])
    monkeypatch.setattr(review, "_pixels", lambda request: pytest.fail("read pixels"))
    monkeypatch.setattr(review.ValidationModels, "_verified_bytes", lambda self: pytest.fail("checked models"))
    with pytest.raises(ValueError):
        review.inspect_frame(review_reference(detector), 120, 112, memoryview(REQUEST.rgb),
                             validation=models, overlap_percent=percent)
    assert not detector.calls and not loaded and not blobs


def test_review_empty_frame_default():
    from gpu_accelerated_face_detection.review import FrameReview

    assert FrameReview({}, {}, {}, {}, {}).overlap_percent == 60


@pytest.mark.parametrize("validate", [False, True])
def test_review_default_can_hide_distinct_depictions_and_restore_only_their_group(validate, presence):
    # 130/200 overlap despite disjoint landmark ranges. The other pair overlaps by 90%.
    rows = (review_row(400), review_row(470), review_row(900), review_row(920))
    models, _, _, outputs = presence
    if validate:
        outputs.extend(mesh_result(-2) for _ in range(3 * len(rows)))
    validation = models if validate else None
    default = review_single_pass(*rows, validation=validation)
    assert default == review_single_pass(*rows, validation=validation, overlap_percent=60)
    assert default.validation == (dict.fromkeys(default.observations, "retained") if validate else {})
    assert default.overlap_percent == 60 and default.suppressed == {"0": "1", "2": "3"}
    assert default.reasons == {"0": OVERLAP, "2": OVERLAP}
    fallback = review_single_pass(*rows, validation=validation, overlap_percent=70)
    assert fallback.observations == default.observations and fallback.sources == default.sources
    assert fallback.overlap_percent == 70 and fallback.suppressed == {"2": "3"}
    assert fallback.reasons == {"2": OVERLAP_70}
    revised = default.keep_separate("0", "1")
    assert revised.overlap_percent == 60 and revised.visible == fallback.visible
    assert revised.suppressed == {"2": "3"} and revised.reasons == {"2": OVERLAP}


@pytest.mark.parametrize("percent,centre,reason", [(70, 556, OVERLAP_70), (60, 568, OVERLAP)])
@pytest.mark.parametrize("step", [-1, 0, 1])
def test_review_overlap_of_smaller_box_at_detector_precision(step, percent, centre, reason):
    from gpu_accelerated_face_detection.review import inspect_frame

    # Right edge 580. Exactly 84/120 at x=556 or 72/120 at x=568.
    other = review_row(centre, side=120, scale=.5, shift=-20)
    if step:
        other[0] = np.nextafter(np.float32(other[0]), np.float32(other[0]+step))
    detector = Detector([review_row(side=160, score=.95)], [other])
    result = inspect_frame(review_reference(detector), 1280, 800, memoryview(bytes(1280*800*3)),
                           small_edge=640, overlap_percent=percent)
    assert len(result.observations) == 2 and len(detector.calls) == 2
    assert result.suppressed == ({"1": "0"} if step < 0 else {})
    assert result.reasons == ({"1": reason} if step < 0 else {})


@pytest.mark.parametrize("percent,start", [(70, 30), (60, 40)])
@pytest.mark.parametrize("left", [0, 2.**-60])
def test_review_preserves_subtraction_residue_at_coverage_threshold(left, percent, start):
    first = review_row(50, side=100, score=.95)
    first[0] = left
    other = review_row(115, side=100)
    other[:4] = [start, 250, 200-start, 100]
    result = review_single_pass(first, other, overlap_percent=percent)
    assert result.observations["0"].box == (left, 250, 100, 350)
    assert result.observations["1"].box == (start, 250, 200, 350)
    assert 100-left == 100  # Binary64 subtraction erases the difference in smaller area.
    assert result.suppressed == ({"1": "0"} if left else {})


def test_review_endpoint_claims_only_its_direct_neighbour():
    # Adjacent overlaps are 75%, endpoints only 50%.
    result = review_single_pass(review_row(460, side=160, score=.95), review_row(500, side=160),
                                review_row(540, side=160))
    assert result.suppressed == {"1": "0"}
    assert set(result.visible) == {"0", "2"}


def test_review_overlap_uses_both_dimensions_and_preserves_a_prior_claim():
    # 80% in each axis is only 64% area. Both leaders could claim the
    # middle row (81%), but only the higher score gets it.
    rows = (review_row(400, 300, 200, score=.95),
            review_row(420, 320, 200, score=.75),
            review_row(440, 340, 200, score=.9))
    assert review_single_pass(*rows).suppressed == {"1": "0", "2": "0"}
    result = review_single_pass(*rows, overlap_percent=70)
    assert result.suppressed == {"1": "0"}
    assert set(result.visible) == {"0", "2"}
    assert result.keep_separate("0", "2") is not result


@pytest.mark.parametrize("layout", ["horizontal", "vertical", "identical"])
def test_review_sparse_and_dense_frames_avoid_all_pairs(layout, monkeypatch):
    from gpu_accelerated_face_detection import review

    comparisons = 0
    overlap = review._over_threshold

    def compare(first, second, overlap_percent):
        nonlocal comparisons
        comparisons += 1
        return overlap(first, second, overlap_percent)

    monkeypatch.setattr(review, "_over_threshold", compare)
    rows = [review_row(i+1 if layout == "horizontal" else 500,
                       i+1 if layout == "vertical" else 300, 1, missing=True) for i in range(700)]
    result = review_single_pass(*rows)
    if layout == "identical":
        assert set(result.visible) == {"699"} and comparisons == 699
    else:
        assert len(result.visible) == len(rows) and comparisons == 0


@pytest.mark.parametrize("missing", [True, False])
def test_review_freezes_group_before_selecting_representative_and_respects_separations(missing):
    result = review_single_pass(review_row(460, side=160), review_row(500, side=160, score=.95, missing=missing),
                                review_row(540, side=160), review_row(900), review_row(920))
    # If the centre lacks a vector, use the right endpoint without reconsidering the left.
    first = {"0": "2", "1": "2"} if missing else {"0": "1", "2": "1"}
    assert result.suppressed == first | {"3": "4"}
    assert result.reasons == {key: OVERLAP for key in result.suppressed}
    assert bool(result.observations["1"].vectors) is not missing
    assert result.keep_separate("0", "3").suppressed == result.suppressed
    revised = result.keep_separate("0", "2")
    assert revised.suppressed == {"3": "4"} and revised.reasons == {"3": OVERLAP}
    assert revised.observations is result.observations and revised.sources is result.sources
    assert set(revised.visible) == {"0", "1", "2", "4"}
    assert all(value is result.observations[key] for key, value in revised.visible.items())
    for mapping in (revised.suppressed, revised.visible, revised.reasons):
        with pytest.raises(TypeError):
            mapping["0"] = None
    final = revised.keep_separate("4", "3")
    assert final.visible == result.observations and not final.suppressed and not final.reasons
    assert result.suppressed == first | {"3": "4"} and revised.suppressed == {"3": "4"}


def test_review_separation_requires_distinct_frame_keys():
    result = review_single_pass(review_row(), review_row())
    for bad in ("0", "2", "01", "", 1, None, []):
        with pytest.raises(ValueError):
            result.keep_separate("0", bad)
        with pytest.raises(ValueError):
            result.keep_separate(bad, "0")


@pytest.mark.parametrize("missing", [False, True])
def test_review_ties_use_numeric_index_even_without_vectors(missing):
    result = review_single_pass(*(review_row(missing=missing) for _ in range(11)))
    assert result.suppressed == {str(index): "10" for index in range(10)}
    assert bool(result.visible["10"].vectors) is not missing


@pytest.mark.parametrize("x", [620, 621])
def test_review_size_and_missing_point_offset_do_not_veto_overlap(x):
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector([review_row(side=320)], [review_row(x, side=80, missing=True, scale=.5, score=.99)])
    result = inspect_frame(review_reference(detector), 1280, 800, memoryview(bytes(1280*800*3)), small_edge=640)
    assert result.observations["1"].box == (x-40, 260, x+40, 340)
    assert not result.observations["1"].vectors and result.observations["0"].vectors
    assert result.suppressed == {"1": "0"} and len(detector.calls) == 2


@pytest.mark.parametrize("kind", [CancelledError, RuntimeError, MemoryError])
def test_review_retained_failure_releases_borrowed_and_computed_data(kind, monkeypatch):
    import gc
    import weakref
    from gpu_accelerated_face_detection import review

    refs = {}
    signal = kind("prior diagnostic")
    try:
        raise signal
    except kind:
        history = signal.__traceback__

    class Observations(dict):
        pass

    validate = review._observations

    def observe(*args):
        original = Observations(validate(*args))
        assert all(face.vectors for face in original.values())
        refs["original"] = weakref.ref(original)
        return original

    monkeypatch.setattr(review, "_observations", observe)

    class Interrupted(Detector):
        def detect(self, image):
            if not self.calls:
                refs["frame"] = weakref.ref(image)
            return super().detect(image)

    def check():
        if "original" in refs:
            raise signal

    def inputs():
        reference = review_reference(Interrupted([review_row()], [review_row(side=160, scale=.5)]), check)
        pixels = memoryview(np.zeros(1280*800*3, np.uint8))
        refs["reference"] = weakref.ref(reference)
        refs["pixels"] = weakref.ref(pixels.obj)
        return reference, 1280, 800, pixels

    with pytest.raises(kind) as retained:
        review.inspect_frame(*inputs(), small_edge=640)
    gc.collect()
    assert retained.value is not signal and signal.__traceback__ is history
    assert set(refs) == {"frame", "original", "reference", "pixels"}
    assert not [key for key, ref in refs.items() if ref() is not None]


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit, CancelledError])
def test_review_probe_sees_callers_active_exception(kind):
    from gpu_accelerated_face_detection.review import inspect_frame

    def probe():
        raise

    signal = kind("caller")
    try:
        raise signal
    except kind:
        history = signal.__traceback__
        with pytest.raises(kind) as retained:
            inspect_frame(review_reference(Detector(), probe), 1, 1, memoryview(bytes(3)))
        if kind is CancelledError:
            assert retained.value is not signal and signal.__traceback__ is history
        else:
            assert retained.value is signal


@pytest.mark.parametrize("missing", [False, True])
def test_review_preserves_originals_without_fresh_context(missing):
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector([review_row(missing=missing, score=.95)], [review_row(side=160, scale=.5)])
    reference = review_reference(detector)
    with memoryview(bytes(1280*800*3)) as pixels:
        result = inspect_frame(reference, 1280, 800, pixels, small_edge=640)
        assert pixels.nbytes == 1280*800*3
    assert [size for size, *_ in detector.calls] == [(1280, 800), (640, 400)]
    assert reference.settings.long_edge == 1600
    assert len(reference.encoder.edges) == (2 if missing else 4)
    assert result.sources == {"0": {0}, "1": {1000000}}
    keep, hide = ("1", "0") if missing else ("0", "1")
    assert result.suppressed == {hide: keep}
    assert result.reasons == {hide: OVERLAP}
    assert set(result.visible) == {keep}
    assert result.visible[keep] is result.observations[keep]
    assert result.visible[keep].vectors
    assert set(result.observations) == {"0", "1"}
    assert "Observation" not in repr(result)
    for mapping in (result.sources, result.observations, result.visible, result.suppressed,
                    result.reasons, result.visible[keep].vectors):
        with pytest.raises(TypeError):
            mapping["0"] = None


def test_review_preserves_adjacent_faces_and_distant_reflections():
    result = review_single_pass(review_row(), review_row(x=715), review_row(x=1100))
    assert result.visible == result.observations and not result.suppressed


def test_review_mixed_passes_include_shared_sources():
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector([review_row(score=.95), review_row(side=160)], [review_row(scale=.5)])
    result = inspect_frame(review_reference(detector), 1280, 800, memoryview(bytes(1280*800*3)), small_edge=640)
    assert result.sources == {"0": {0, 1000000}, "1": {0}}
    assert result.suppressed == {"1": "0"} and len(detector.calls) == 2


@pytest.mark.parametrize("code,expected", [(None, MemoryError), (1455, MemoryError), (5, RuntimeError)])
def test_review_parent_pipe_failure(monkeypatch, code, expected):
    from unittest.mock import MagicMock
    from gpu_accelerated_face_detection.review import inspect_frame

    child = MagicMock()
    error = OSError(errno.ENOMEM, "private") if code is None else OSError(0, "private", None, code)
    child.communicate.side_effect = [error, (b"", None)]
    monkeypatch.setattr(subprocess, "Popen", MagicMock(return_value=child))
    detector = Detector([review_row(1000, scale=.8)]*4, [review_row(1000)]*4, [review_row(280)]*4)
    with pytest.raises(expected) as caught:
        inspect_frame(review_reference(detector), 2000, 1000, memoryview(bytes(2000*1000*3)))
    assert child.communicate.call_count == 2
    assert not caught.value.args and caught.value.__context__ is None


@pytest.mark.parametrize("cancel", [True, False])
def test_review_fault_aborts_without_partial_publication(cancel):
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector([review_row()], [review_row(side=160, scale=.5)])

    def check():
        if len(detector.calls) == 2:
            if cancel:
                return True
            raise RuntimeError

    with pytest.raises(CancelledError if cancel else RuntimeError):
        inspect_frame(review_reference(detector, check), 1280, 800, memoryview(bytes(1280*800*3)), small_edge=640)


@pytest.mark.parametrize("options,expected", [({}, {"0": "2", "1": "2"}), ({"overlap_percent": 70}, {"1": "2"})])
def test_review_restores_tile_offsets_before_greedy_selection(options, expected):
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector([review_row(970, side=160, scale=.8)], [review_row(1000, side=160)],
                        [review_row(1030-720, side=160)])
    result = inspect_frame(review_reference(detector), 2000, 1000, memoryview(bytes(2000*1000*3)), **options)
    assert result.sources == {"0": {0}, "1": {1}, "2": {2}}
    assert result.observations["2"].box == (950, 220, 1110, 380)
    assert result.suppressed == expected and len(detector.calls) == 3


def test_review_validates_late_rows_even_after_duplicate():
    from gpu_accelerated_face_detection.review import inspect_frame

    bad = review_row(200, 200, score=2)
    detector = Detector([review_row()], [review_row(side=160, scale=.5), bad])
    with pytest.raises(ValueError):
        inspect_frame(review_reference(detector), 1280, 800, memoryview(bytes(1280*800*3)), small_edge=640)


def test_review_validates_borrowed_pixels_and_requested_scale_before_inference():
    from gpu_accelerated_face_detection.review import inspect_frame

    detector = Detector()
    reference = review_reference(detector)
    for pixels, edge in ((memoryview(b"ab"), None), (memoryview(b"abcdef")[::2], None),
                         (memoryview(b"abc"), True), (memoryview(b"abc"), 1601)):
        with pytest.raises(ValueError):
            inspect_frame(reference, 1, 1, pixels, small_edge=edge)
    assert not detector.calls


def test_upright_pixels_and_flip_normalization():
    """Catch double orientation, wrong channel order and averaging raw magnitudes."""
    detector = Detector([FACE])
    encoder = Encoder([3, 0], [0, 4])
    result = session(detector, encoder).analyze(REQUEST)
    assert result.status == "ok", result
    assert detector.calls == [((120, 112), [0, 0, 255], [255, 0, 0])]
    assert encoder.aligned == [((112, 120, 3), FACE)]
    assert encoder.edges == [([0, 0, 255], [0, 0, 0]), ([0, 0, 0], [0, 0, 255])]
    face, = result.observations.values()
    assert face.box == (10, 5, 100, 105)
    assert face.landmarks == ((30, 40), (70, 40), (50, 60), (35, 80), (65, 80))
    assert struct.unpack("<2f", face.vectors["xy"]) == pytest.approx((.70710678, .70710678))


@pytest.mark.parametrize("point", [float("nan"), -1, 180, 85, 70])
def test_bad_eye_keeps_box_without_alignment(point):
    """Missing, outside, reversed and coincident eyes cannot reach native code."""
    bad = FACE.copy()
    bad[4] = point
    encoder = Encoder()
    result = session(Detector([bad]), encoder).analyze(REQUEST)
    face, = result.observations.values()
    assert face.landmarks is None and face.box == (10, 5, 100, 105)
    assert face.missing == {"xy": "missing-landmarks"} and not encoder.aligned


@pytest.mark.parametrize("other", [[-1, 0], [1], [float("inf"), 1], [0, float("nan")], [0, 0]])
def test_invalid_embedding_retains_detection(other):
    """An illegal flip or zero sum must never become a valid vector."""
    face, = session(Detector([FACE]), Encoder([1, 0], other)).analyze(REQUEST).observations.values()
    assert not face.vectors and face.missing == {"xy": "invalid-vector"}


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
@pytest.mark.parametrize("bits", [0x7f800001, 0x7fc00000], ids=["signaling", "quiet"])
@pytest.mark.parametrize("flipped", [False, True])
def test_nonfinite_view_preserves_sibling(operation, bits, flipped):
    """Reject either NaN payload locally even when widening it would raise."""
    class ViewEncoder(Encoder):
        def feature(self, crop):
            mirrored = crop[0, -1, 2] == 255
            if self.aligned[-1][1][0] == 10 and mirrored == flipped:
                return np.array([[bits, 0]], np.uint32).view(np.float32)
            return np.array([[0, 1]], np.float32)

    active = session(Detector([FACE, shifted(20)]), ViewEncoder())
    valid = {"xy": struct.pack("<ff", 0, 1)}
    missing = {"xy": "invalid-vector"}
    with np.errstate(all="raise"):
        strict = np.geterr()
        if operation == "analyze":
            result = active.analyze(REQUEST)
            assert result.status == "ok", result
            bad, good = result.observations.values()
            assert bad.box[0] == 10 and bad.missing == missing and not bad.vectors
            assert good.box[0] == 20 and good.vectors == valid
        else:
            result = active.reembed(reembed_request())
            assert result.status == "ok", result
            assert result.missing == {"first": missing}
            assert result.vectors == {"second": valid}
        assert np.geterr() == strict


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
@pytest.mark.parametrize("small,rounded", [(2**-60, 0.), (3 * 2**-51, 2**-149)])
def test_embedding_rounds_tiny_components(operation, small, rounded):
    """Round to zero or the least FP32 subnormal even under strict caller settings."""
    feature = [2**100, small]
    encoder = Encoder(feature, feature)
    active = session(Detector([FACE]), encoder)
    expected = {"xy": struct.pack("<ff", 1, rounded)}
    with np.errstate(all="raise"):
        strict = np.geterr()
        if operation == "analyze":
            result = active.analyze(REQUEST)
            assert result.status == "ok", result
            face, = result.observations.values()
            assert face.vectors == expected
        else:
            request = reembed_request()
            result = active.reembed(replace(request, geometry={"first": request.geometry["first"]}))
            assert result.status == "ok", result
            assert result.vectors == {"first": expected}
        assert np.geterr() == strict


def test_subnormal_crop_coordinate_under_strict_settings():
    """Preserve subnormal rounding when converting stored coordinates to the native row."""
    from gpu_accelerated_face_detection._reference import _publish_geometry

    request = reembed_request()
    face = request.geometry["first"]
    # Just above the FP32 midpoint, but exactly on it when rounded to binary64.
    x = Fraction(2**-150) + Fraction(2**-205)
    encoder = Encoder([1, 0], [1, 0])
    with np.errstate(all="raise"):
        box, points = _publish_geometry((0, 5, 100, 105), ((x, 40), *face.landmarks[1:]))
        stored = replace(face, box=box, landmarks=points)
        result = session(Detector(), encoder).reembed(replace(request, geometry={"first": stored}))
    assert result.status == "ok", result
    assert encoder.aligned[0][1][4] == 2**-149


def test_quality_measurements_are_separate_from_confidence():
    """A high-scoring flat, dark crop gives no evidence of sharpness."""
    result = session(Detector([FACE]), Encoder([1, 2], [1, 2])).analyze(
        replace(REQUEST, rgb=bytes(len(REQUEST.rgb))))
    face, = result.observations.values()
    assert face.tier == "uncertain" and face.score == .875
    assert face.cues.eye_distance == 40 and face.cues.roll_degrees == 0
    assert face.cues.laplacian_variance == face.cues.mean_luma == 0


def panorama(width):
    """Native columns encode their x coordinate in two RGB channels."""
    image = np.zeros((1280, width, 3), np.uint8)
    image[:, :, 0] = np.arange(width) // 256
    image[:, :, 1] = np.arange(width) % 256
    return replace(REQUEST, rgb=image.tobytes(), width=width, height=1280)


def shifted(x, score=.875):
    """A 100-square face at y=10 with five interior points."""
    return [x, 10, 100, 100, x+20, 40, x+80, 40, x+50, 60, x+30, 90, x+70, 90, score]


@pytest.mark.parametrize("width,origins", [(2304, [0, 1024]), (4032, [0, 1024, 2048, 2752])])
def test_seam_and_adjacent_reflections(width, origins):
    """C1. Two reflections across the seam and a bystander at the far border."""
    tiles = [[shifted(1050)], [shifted(26), shifted(126)]]
    tiles.extend([] for _ in origins[2:])
    tiles[-1].append(shifted(1180))
    detector = Detector([], *tiles)
    encoder = Encoder(*([[1, 0]] * 6))
    result = session(detector, encoder, tiles=True, minimum_iou=.7, point_tolerance=.08).analyze(panorama(width))
    assert result.status == "ok", result
    assert detector.calls[0][0][0] == 1600
    assert [r*256 + g for _, (_, g, r), _ in detector.calls[1:]] == origins
    assert sorted(face.box for face in result.observations.values()) == [
        (1050, 10, 1150, 110), (1150, 10, 1250, 110), (width-100, 10, width, 110),
    ]
    assert len(encoder.aligned) == 3


@pytest.mark.parametrize("weighted,left", [(False, 1050), (True, 1051)])
def test_comparison_fuses_boxes_and_corresponding_landmarks(weighted, left):
    """A 3:1 ratio moves each point one pixel in the weighted candidate."""
    detector = Detector([], [shifted(1050, .75)], [shifted(30, .25)])
    encoder = Encoder([1, 0], [1, 0])
    result = session(detector, encoder, tiles=True, minimum_iou=.7,
                     point_tolerance=.08, weighted=weighted).analyze(panorama(2304))
    face, = result.observations.values()
    assert face.box == (left, 10, left+100, 110)
    assert face.landmarks[0] == (left+20, 40)
    assert encoder.aligned[0][1][4] == left+20


def tiled(first, second, *, weighted=False, iou=.7):
    """Run two overlapping native passes and an empty global pass."""
    detector = Detector([], first, second)
    encoder = Encoder(*([[1, 0]] * (2 * (len(first) + len(second)))))
    return session(detector, encoder, tiles=True, minimum_iou=iou,
                   point_tolerance=.08, weighted=weighted).analyze(panorama(2304))


@pytest.mark.parametrize("weighted,iou", [(False, .95), (False, .7), (True, .7)])
def test_tile_border_preserves_native_extent(weighted, iou):
    result = tiled([shifted(1190)], [shifted(166)], weighted=weighted, iou=iou)
    face, = result.observations.values()
    assert face.box == (1190, 10, 1290, 110)
    assert face.landmarks[1] == (1270, 40)


def test_only_photo_edges_clip_geometry():
    result = tiled([shifted(1210)], [shifted(-35), shifted(1190)])
    faces = {face.box: face for face in result.observations.values()}
    assert faces[1210, 10, 1310, 110].landmarks[1] == (1290, 40)
    assert faces[989, 10, 1089, 110].landmarks[0] == (1009, 40)
    assert faces[2214, 10, 2304, 110].landmarks[1] == (2294, 40)


@pytest.mark.parametrize("first,second", [([shifted(1280)], []), ([], [shifted(-100)])])
def test_outside_tile_cannot_be_recovered_by_offset(first, second):
    assert tiled(first, second).status == "failed"


@pytest.mark.parametrize("x", [1050.1, 999.1, 1024.00005])
@pytest.mark.parametrize("delta", [0, .001])
def test_incomplete_match_accounts_for_local_fp32_rounding(x, delta):
    incomplete = shifted(x, .95)
    incomplete[4] = float("nan")
    result = tiled([incomplete], [shifted(x-1024+delta)])
    faces = list(result.observations.values())
    assert len(faces) == (2 if delta else 1)
    assert sum(bool(face.vectors) for face in faces) == 1


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("offset", [0, 1, -1])
def test_closest_neighbour_wins_even_with_competing_match(weighted, reverse, offset):
    if reverse:
        result = tiled([shifted(1056+offset, .95)], [shifted(26, .75), shifted(32)], weighted=weighted)
    else:
        result = tiled([shifted(1050, .75), shifted(1056)], [shifted(32+offset, .95)], weighted=weighted)
    first, second = sorted(result.observations.values(), key=lambda face: face.box)
    assert first.box == (1050, 10, 1150, 110) and first.landmarks[0] == (1070, 40)
    expected = 1056 + offset * (.95 / (.875 + .95) if weighted else 1)
    assert second.box[0] == pytest.approx(expected)
    assert second.landmarks[0][0] == pytest.approx(expected+20)


@pytest.mark.parametrize("weighted,swap,reverse,index,ulps", list(product(
    (False, True), (False, True), (False, True), (0, 1), (1, 2),
)))
def test_distinct_tile_displacements(weighted, swap, reverse, index, ulps):
    """Only the farther reflection survives unmerged, even one FP32 step above y=1."""
    pair = [shifted(x - (1024 if swap else 0), .5) for x in (1050, 1058)]
    single = shifted(1054 if swap else 30, .95)
    for row in (*pair, single):
        row[1] = 1
    top = pair[index][1] = 1 + ulps * 2**-23
    if reverse:
        pair.reverse()
    result = tiled([single], pair, weighted=weighted) if swap else tiled(pair, [single], weighted=weighted)
    assert result.status == "ok"
    survivor, merged = sorted(result.observations.values(), key=lambda face: face.score)
    left = (1050, 1058)[index]
    assert survivor.box == (left, top, left+100, top+100)
    assert survivor.landmarks == tuple(zip(shifted(left)[4:14:2], shifted(left)[5:14:2]))
    x = 1054 + (4 - 8*index) * .5 / (.5 + float(np.float32(.95))) if weighted else 1054
    assert merged.box == pytest.approx((x, 1, x+100, 101), rel=0, abs=1e-10)
    assert merged.landmarks[0] == pytest.approx((x+20, 40), rel=0, abs=1e-10)


@pytest.mark.parametrize("vertical,swap,reverse", list(product((False, True), repeat=3)))
@pytest.mark.parametrize("move_corners", [False, True])
@pytest.mark.parametrize("farther", [0, 1, None])
def test_seven_term_edge_cost(vertical, swap, reverse, move_corners, farther):
    """Keep the farther face, breaking only genuine ties by canonical order."""
    pair = [shifted(x - (1024 if swap else 0), .5) for x in (1050, 1058)]
    single = shifted(1054 if swap else 30, .95)
    if move_corners:
        # Two corners and both eyes each move 4 + 2**-50 measured pixels.
        # Together they contribute one full step above the baseline cost of 28.
        for i, row in enumerate((*pair, single)):
            row[1] = row[5] = row[7] = .25 + (3*2**-25 if i == farther else 0)
    else:
        # The first eye moves 3 + 5*2**-51 measured pixels. With the other
        # six terms totalling 15, that excess crosses half a step above 18.
        single[1], single[5] = 0, 1
        for i, row in enumerate(pair):
            row[1], row[5] = 0, 1 + (2**-23 if i == farther else 0)
            for column, gap in zip(range(4, 14, 2), (3, 2, 2, 2, 1)):
                row[column] = single[column] + (-1024 if swap else 1024) + (2*i-1)*gap
    if reverse:
        pair.reverse()
    tiles = [[orient(row, vertical) for row in pair], [orient(single, vertical)]]
    if swap:
        tiles.reverse()
    w, h = (128, 2304) if vertical else (2304, 128)
    active = session(Detector([], *tiles), Encoder(*([[1, 0]] * 4)),
                     tiles=True, minimum_iou=.7, point_tolerance=.08)
    result = active.analyze(replace(REQUEST, width=w, height=h, rgb=bytes(w*h*3)))
    assert result.status == "ok", result
    survivor, merged = sorted(result.observations.values(), key=lambda face: face.score)
    assert survivor.score == .5 and survivor.box[int(vertical)] == (1050 if farther == 0 else 1058)
    assert merged.box[int(vertical)] == 1054
    assert survivor.vectors and merged.vectors


@pytest.mark.parametrize("rows", [
    [[(0.,), (0.,)], [(0.,), (0.,)]],
    [[(math.nextafter(28., 29.),), (28.,)], [(28.,), (28.,)]],
    [[(28.,), (math.nextafter(28., 29.),)], [(28.,), (28.,)], [None, (29.,)]],
    [[(0.,), (2.**100,)], [(2.**100,), None]],
    [[(2.**100,), (2.**100,)], [(2.**-100,), (2.**-99,)]],
    [[(28., math.nextafter(28., 29.)), (28.,)], [(28., 28.), (28.,)]],
    [[(1., 1., 2.), (1.,)], [(1., 1., 2.), (math.nextafter(1., 2.),)]],
])
def test_sparse_assignment_against_exhaustive_means(rows):
    """Enumerate all partial injections, charging each group its exact mean distance."""
    from gpu_accelerated_face_detection._association import _assign_pass

    groups, matches = {}, []
    for distances in rows[0]:
        start = len(matches)
        groups[start] = list(range(start, start + len(distances)))
        matches.extend({} for _ in distances)
    indices = range(len(matches), len(matches) + len(rows))
    for row in rows:
        matches.append({member: cost for group, distances in zip(groups.values(), row)
                        if distances for member, cost in zip(group, distances, strict=True)})

    def objective(choice):
        means = [sum(map(Fraction, row[column])) / len(row[column])
                 for row, column in zip(rows, choice) if column is not None]
        return -len(means), sum(means)

    options = [[None, *(i for i, costs in enumerate(row) if costs)] for row in rows]
    expected = min(objective(choice) for choice in product(*options)
                   if len(set(choice) - {None}) == len(rows) - choice.count(None))
    assignment = _assign_pass(indices, groups, matches, lambda: None)
    actual = [list(groups).index(assignment[i]) if i in assignment else None for i in indices]
    assert len(set(assignment.values())) == len(assignment)
    assert objective(actual) == expected


@pytest.mark.parametrize("status", ["failed", "resource-limit", "cancelled"])
def test_sparse_assignment_failure_is_atomic(monkeypatch, status):
    """A solver exception or cancellation before publication invalidates the batch."""
    from concurrent.futures import CancelledError
    from gpu_accelerated_face_detection import _association

    solve = _association.nx.max_weight_matching
    called = False

    def interrupt(*args, **kwargs):
        nonlocal called
        called = True
        if status == "resource-limit":
            raise MemoryError
        if status == "failed":
            raise ValueError
        return solve(*args, **kwargs)

    def check():
        if called:
            raise CancelledError

    monkeypatch.setattr(_association.nx, "max_weight_matching", interrupt)
    detector = Detector([], [shifted(1050), shifted(1056)], [shifted(26), shifted(32)])
    encoder = Encoder([1, 0], [1, 0])
    result = session(detector, encoder, check, tiles=True, minimum_iou=.7,
                     point_tolerance=.08).analyze(panorama(2304))
    assert called and result.status == status and not hasattr(result, "observations")
    assert not encoder.aligned


@pytest.mark.parametrize("weighted,iou", [(True, .7), (False, .8)])
@pytest.mark.parametrize("reverse_first", [False, True])
@pytest.mark.parametrize("reverse_second", [False, True])
def test_joint_tile_matches_preserve_both_depictions(weighted, iou, reverse_first, reverse_second):
    """Equal total box motion favours exact points. At .8 only one full pairing exists."""
    class EyeEncoder:
        """Carry the panorama's left-eye pixel through alignment and either flip."""

        def alignCrop(self, image, face):
            x, y = face[0, 4:6]
            return np.full((112, 112, 3), image[int(y), int(x)], np.uint8)

        def feature(self, crop):
            _, g, r = crop[0, 0].tolist()
            return np.array([{1070: [1, 0], 1076: [0, 1]}[256*r + g]], np.float32)

    first = [shifted(1050), shifted(1056)]
    second = [shifted(26), shifted(32)]
    for row in second:
        row[0] += 7
    if reverse_first:
        first.reverse()
    if reverse_second:
        second.reverse()
    result = session(Detector([], first, second), EyeEncoder(), tiles=True, minimum_iou=iou,
                     point_tolerance=.08, weighted=weighted).analyze(panorama(2304))
    assert result.status == "ok", result
    offset = 3.5 if weighted else 0
    assert [(face.box, face.landmarks[0], face.vectors) for face in result.observations.values()] == [
        ((1050+offset, 10, 1150+offset, 110), (1070, 40), {"xy": struct.pack("<ff", 1, 0)}),
        ((1056+offset, 10, 1156+offset, 110), (1076, 40), {"xy": struct.pack("<ff", 0, 1)}),
    ]


@pytest.mark.parametrize("column,value,toward", [
    (1, 10, 11), (1, 8, 7), (1, 0, 1), (2, 100, 101), (3, 100, 101), (3, 128, 127),
    (3, np.finfo(np.float32).max, 0),
])
@pytest.mark.parametrize("reverse", [True, False])
def test_distinct_fp32_measurements_are_not_coincident(column, value, toward, reverse):
    """Adjacent observations meet only at a midpoint, including at a change of exponent."""
    incomplete = shifted(1050)
    incomplete[4] = float("nan")
    other = shifted(26)
    incomplete[column] = value
    other[column] = np.nextafter(np.float32(value), np.float32(toward))
    if reverse:
        incomplete[column], other[column] = other[column], incomplete[column]
    result = tiled([incomplete], [other])
    assert len(result.observations) == 2
    assert sum(bool(face.vectors) for face in result.observations.values()) == 1


def orient(row, vertical):
    """Transpose a detector row to exercise the other axis."""
    if not vertical:
        return row
    return [v for i in range(0, 14, 2) for v in (row[i+1], row[i])] + [row[-1]]


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("point", [0., math.nan])
@pytest.mark.parametrize("extent", [2**-50, 2**-48, 2**-47-2**-71, 2**-47, 2**-47+2**-70, 2**-46])
def test_positive_extent_round_trip(vertical, point, extent):
    """Keep the one-step box across the rounding midpoint, alongside a usable sibling."""
    tiny = orient([64, 5, extent, 100, *([point] * 10), .5], vertical)
    detector = Detector([FACE, tiny])
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(detector, encoder)
    result = active.analyze(REQUEST)
    assert result.status == "ok", result
    good, small = result.observations.values()
    assert good.box == (10, 5, 100, 105) and good.vectors == {"xy": struct.pack("<ff", 1, 0)}
    assert small.box == ((5, 64, 105, 64+2**-46) if vertical else (64, 5, 64+2**-46, 105))
    assert small.landmarks is None and small.missing == {"xy": "missing-landmarks"}
    assert small.tier == "unusable" and not small.vectors

    stored = reembed_request()
    box = tuple(json.loads(json.dumps(small.box)))
    saved = replace(stored.geometry["first"], box=box, landmarks=None)
    again = active.reembed(replace(stored, geometry={"tiny": saved, "good": stored.geometry["first"]}))
    assert again.status == "ok" and again.vectors == {"good": good.vectors}
    assert again.missing == {"tiny": {"xy": "incompatible-geometry"}}
    assert len(detector.calls) == 1 and len(encoder.aligned) == 2


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("start,extent", [(64, 0), (120, 2**-50), (-2**-50, 2**-50)])
def test_invisible_extent_still_fails(vertical, start, extent):
    """Rounding must never rescue an empty interval or an off-frame detection."""
    row = orient([start, 5, extent, 100, *([math.nan] * 10), .5], vertical)
    result = session(Detector([row]), Encoder()).analyze(REQUEST)
    assert result.status == "failed" and not hasattr(result, "observations")


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("offset,count", [
    (2**-15, 1), (2**-14, 1), (np.nextafter(np.float32(2**-14), np.inf), 2),
])
def test_disjoint_tiny_boxes_can_share_a_rounding_cell(vertical, offset, count):
    """1024 rounds from up to 2**-14 above it, well beyond this box's extent."""
    def incomplete(x):
        return orient([x, 10, 2**-16, 100, *([float("nan")] * 10), .875], vertical)

    detector = Detector([], [incomplete(1024)], [incomplete(offset)])
    w, h = (1280, 2304) if vertical else (2304, 1280)
    result = session(detector, Encoder(), tiles=True, minimum_iou=.7, point_tolerance=.08).analyze(
        replace(REQUEST, width=w, height=h, rgb=bytes(w*h*3)))
    assert result.status == "ok", result
    assert len(result.observations) == count
    assert all(face.missing == {"xy": "missing-landmarks"} for face in result.observations.values())


def scaled_faces(side, first, native=None, *, weighted=False, vertical=False, other=None):
    """Run a resized pass and optionally the four native windows of a square."""
    rows = [orient(row, vertical) for row in (native, other) if row]
    detector = Detector([orient(first, vertical)], *([rows, [], [], []] if rows else []))
    settings = dict(tiles=True, minimum_iou=.7, point_tolerance=.08, weighted=weighted) if native else {}
    encoder = Encoder(*([[1, 0]] * (2+2*len(rows))))
    result = session(detector, encoder, **settings).analyze(
        replace(REQUEST, width=side, height=side, rgb=bytes(side*side*3)))
    assert result.status == "ok", result
    assert detector.calls[0][0] == (1600, 1600)
    faces = list(result.observations.values())
    assert len(encoder.aligned) == sum(bool(face.vectors) for face in faces)
    return faces


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("start,extent", [
    (1600-2**-13, 2**-50), (1600-2**-12, 2**-50), (64, 2**-47),
])
def test_scaled_extent_encloses_exact_box(vertical, start, extent):
    """Near the border each edge can need adjustment. At 64 both need it."""
    row = [start, 5, extent, 100, *([math.nan] * 10), .5]
    face, = scaled_faces(1601, row, vertical=vertical)
    scale = Fraction(1601, 1600)
    low, high = Fraction(start)*scale, (Fraction(start)+Fraction(extent))*scale
    assert float(low) == float(high)
    left, right = face.box[int(vertical)::2]
    assert 0 <= left <= low < high <= right <= 1601
    assert math.nextafter(left, math.inf) > low and math.nextafter(right, -math.inf) < high
    assert face.box[1-int(vertical)::2] == (float(5*scale), float(105*scale))
    assert face.missing == {"xy": "missing-landmarks"}


def neighbours(value):
    """The FP32 predecessor, the value and the successor."""
    value = np.float32(value)
    return np.nextafter(value, -np.inf), value, np.nextafter(value, np.inf)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("edge,column,expected", [(99.5, 4, [False, True, True]),
                                                  (199.5, 6, [True, False, False])])
def test_scaled_half_open_alignment(vertical, edge, column, expected):
    """The first pixel centre maps to 110 and the excluded far edge to 220."""
    first = [100, 100, 100, 100, 120, 130, 180, 130, 150, 150, 130, 170, 170, 170, .8]
    for coordinate, valid in zip(neighbours(edge), expected):
        first[column] = coordinate
        face, = scaled_faces(1760, first, vertical=vertical)
        assert bool(face.vectors) == valid
    assert face.box == (110., 110., 220., 220.)
    assert all(type(v) is float for v in face.box)


def test_scaled_alignment_after_fusion():
    """Two inclusive tops stay inclusive at the mean, including in alignCrop."""
    first = [100, 100, 100, 100, 120, 99.5, 180, 130, 150, 150, 130, 170, 170, 170, .8]
    native = [110, 112, 110, 110, 132, 111.5, 198, 143, 165, 165, 143, 187, 187, 187, .8]
    face, = scaled_faces(1760, first, native, weighted=True)
    assert face.vectors and face.box[1] == 111 and face.landmarks[0][1] == 110.5


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("start,expected", [(101, (False, True, True)), (1, (False, False, True))])
def test_scaled_inclusive_centre_requires_native_eligibility(vertical, start, expected):
    """At start 1, the centre rounds below 1.2675 in FP32 before publication."""
    first = [start, 100, 100, 100, 0, 120, start+80, 130, start+50, 150,
             start+30, 170, start+70, 170, .875]
    for point, valid in zip(neighbours(start-.5), expected):
        first[4] = point
        face, = scaled_faces(2028, first, vertical=vertical)
        assert bool(face.vectors) == valid


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_published_inclusive_centre_round_trip(vertical, weighted):
    """The scaled edge and eye straddle 128, where binary64 spacing doubles."""
    first = [101, 100, 100, 100, 100.5, 120, 180, 130, 150, 150, 130, 170, 170, 170, .875]
    native = [128, 127, 127, 127, 127.5, 152, 228, 165, 190, 190, 165, 216, 216, 216, .875]
    detector = Detector([orient(first, vertical)], [orient(native, vertical)], [], [], [])
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(detector, encoder, tiles=True, minimum_iou=.7, point_tolerance=.08,
                     weighted=weighted)
    request = replace(REQUEST, width=2028, height=2028, rgb=bytes(2028**2*3))
    result = active.analyze(request)
    assert result.status == "ok", result
    face, = result.observations.values()
    axis = int(vertical)
    edge = Fraction("128.00875" if weighted else "128.0175")
    assert face.box[axis] == float(edge)
    assert face.vectors == {"xy": struct.pack("<ff", 1, 0)}
    assert all(type(v) is float for row in (face.box, *face.landmarks) for v in row)
    assert Fraction(face.landmarks[0][axis]) + Fraction(1, 2) >= Fraction(face.box[axis])
    original = check_geometry_round_trip(active, request, face, detector, encoder)
    assert original[4+axis] == float(np.float32(float(edge)-.5))


def check_geometry_round_trip(active, request, face, detector, encoder):
    """Re-embed the JSON geometry without detection and return the original crop row."""
    box, points = json.loads(json.dumps((face.box, face.landmarks)))
    stored = reembed_request()
    geometry = replace(stored.geometry["first"], width=request.width, height=request.height,
                       box=tuple(box), landmarks=tuple(map(tuple, points)))
    again = active.reembed(replace(stored, width=request.width, height=request.height, rgb=request.rgb,
                                   geometry={"saved": geometry}))
    assert again.status == "ok" and again.vectors == {"saved": face.vectors}
    assert len(detector.calls) == 5
    (_, original), (_, repeated) = encoder.aligned
    assert original[:-1] == repeated[:-1]
    return original


def midpoint_rows(direction, case):
    """Project one eye near a midpoint on either side of 102 in a 1640px frame."""
    h = 2**-17
    top, tile_top = (100-h, 102.5-2*h) if case == "edge" else (96, 98)
    first = [100, top, 100, 100, 120, 99.5+direction*h, 180, 130, 150, 150, 130, 170, 170, 170, .92]
    tile = [102.5, tile_top, 102.5, 102.5, 123, 102+direction*2*h, 184.5, 133,
            153.75, 153.75, 133, 174, 174, 174, .874]
    if case == "tie":
        first[-1], tile[-1] = .9375, .890625  # Exact 20:19 ratio in FP32.
    if case == "adjust":
        # The perpendicular inclusive edge rounds up past its binary64 centre.
        first[0], first[4] = 125, 124.5
        tile[0], tile[4] = 128+16*h, 127.5+16*h
    return first, tile


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("direction,case", [
    (-1, "edge"), (-1, "interior"), (1, "interior"), (1, "adjust"), (1, "tie"),
])
def test_fused_eye_rounds_directly_to_native(vertical, direction, case):
    """Keep the nearest FP32 point through publication and stored geometry reuse."""
    h = 2**-17
    first, tile = midpoint_rows(direction, case)
    detector = Detector([orient(first, vertical)], [orient(tile, vertical)], [], [], [])
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(detector, encoder, tiles=True, minimum_iou=.7, point_tolerance=.08,
                     weighted=True)
    request = replace(REQUEST, width=1640, height=1640, rgb=bytes(1640**2*3))
    result = active.analyze(request)
    assert result.status == "ok", result
    face, = result.observations.values()
    assert face.vectors == {"xy": struct.pack("<ff", 1, 0)}
    original = check_geometry_round_trip(active, request, face, detector, encoder)
    axis = int(not vertical)
    midpoint = 102+direction*1.5*h
    # The global eye is 41/40 steps from 102 and the tile eye is two steps
    # away. Only an exact tie should select the even endpoint two steps out.
    a, b = (Fraction(float(np.float32(row[-1]))) for row in (first, tile))
    steps = (a*Fraction(41, 40) + b*2)/(a+b)
    tie = case == "tie"
    assert Fraction(3, 2)-steps == (0 if tie else Fraction(1, 1203933040))
    assert float(102+direction*steps*Fraction(h)) == midpoint
    assert original[4+axis] == 102+direction*h*(2 if tie else 1)
    assert face.landmarks[0][axis] == (midpoint if tie else math.nextafter(midpoint, 102))
    # Keep full precision on unrelated coordinates, including in the slow path.
    nose = (a*Fraction("153.7625")+b*Fraction("153.75"))/(a+b)
    assert face.landmarks[2] == (float(nose), float(nose))
    if case == "adjust":
        left = (a*Fraction("128.125")+b*Fraction(tile[0]))/(a+b)
        assert face.box[1-axis] == float(left)
        assert face.landmarks[0][1-axis] == math.nextafter(float(left-Fraction(1, 2)), math.inf)


@pytest.mark.parametrize("weighted", [False, True])
def test_fused_eye_inclusive_edge_score_neighbours(weighted):
    """Increasing tile weight takes the eye below the midpoint and outside in FP32."""
    h = 2**-17
    first, tile = midpoint_rows(-1, "edge")
    for score, eligible in zip(neighbours(.874), (True, True, not weighted)):
        tile[-1] = score
        face, = scaled_faces(1640, first, tile, weighted=weighted)
        assert bool(face.vectors) == eligible
        if eligible:
            assert float(np.float32(face.landmarks[0][1])) == 102-h
        else:
            assert face.landmarks is None and face.missing == {"xy": "missing-landmarks"}


@pytest.mark.parametrize("vertical", [False, True])
def test_exclusive_edge_rounds_onto_native_centre(vertical):
    """The positive offset vanishes in 100 + offset, even in binary64."""
    row = [2**-60, 5, 100, 100, 30, 40, 99.5, 40, 50, 60, 35, 80, 65, 80, .875]
    for offset, valid in ((0., False), (2**-60, True)):
        row[0] = offset
        encoder = Encoder([1, 0], [1, 0])
        face, = session(Detector([orient(row, vertical)]), encoder).analyze(REQUEST).observations.values()
        assert bool(face.vectors) == valid
        if valid:
            assert face.box[2+int(vertical)] == math.nextafter(100., math.inf)
            assert encoder.aligned[0][1][6+int(vertical)] == 99.5


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_scaled_incomplete_contact(vertical, weighted):
    """Global lower and native upper endpoints touch at 126 + 3.5 steps."""
    step = 2**-17
    first = [100, 100, 90+3*step, 90, np.nan, 120, 170, 120, 145, 145, 120, 170, 170, 170, .8]
    for extent, count in zip(neighbours(126+3*step), (2, 2, 1)):
        native = [140, 140, extent, 126, 160, 170, 240, 170, 195, 200, 170, 230, 221, 230, .8]
        faces = scaled_faces(2240, first, native, weighted=weighted, vertical=vertical)
        assert len(faces) == count
        assert sum(bool(face.vectors) for face in faces) == 1


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("x,nx", [(364, 490), (264, 360)])
def test_scaled_iou_translation(vertical, weighted, x, nx):
    """A 91 by 130 box wholly inside a 130 square has exactly .7 IoU."""
    points = [x+25, 130, x+70, 130, x+50, 150, x+25, 170, x+70, 170]
    first = [x, 100, 100, 100, *points, .8]
    for extent, count in zip(neighbours(91), (2, 1, 1)):
        native = [nx, 130, extent, 130, *((p+.5)*1.3-.5 for p in points), .8]
        faces = scaled_faces(2080, first, native, weighted=weighted, vertical=vertical)
        assert len(faces) == count and all(face.vectors for face in faces)


def test_scaled_tie_translation():
    """Interchanging -.2 and 3.8 pixel offsets leaves the same corner distance."""
    remaining = []
    for x, nx in [(264, 343), (464, 603)]:
        points = [x+25, 494, x+70, 494, x+50, 514, x+25, 534, x+70, 534]
        first = [x, 464, 100, 100, *points, .9]
        scaled = [(p+.5)*1.3-.5 for p in points]
        a = [nx, 607, 130, 130, *scaled, .8]
        b = [nx+4, 603, 130, 130, *scaled, .8]
        merged, other = scaled_faces(2080, first, a, other=b)
        assert merged.box[:2] == (nx+.2, 603.2)
        remaining.append(other.box[1])
    assert remaining[0] == remaining[1]


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("y,equal_count", [(129.5, 1), (130, 2)])
def test_scaled_point_distance(vertical, weighted, y, equal_count):
    """142.5 is exact. FP32 143.05 adds an orthogonal error to the 8.8px delta."""
    for eye, count in zip(neighbours(122.5), (1, equal_count, 2)):
        points = [y, 170, 130, 150, 150, 130, 170, 170, 170]
        first = [100, 100, 100, 100, eye, *points, .8]
        native = [110, 110, 110, 110, 126, *((p+.5)*1.1-.5 for p in points), .8]
        faces = scaled_faces(1760, first, native, weighted=weighted, vertical=vertical)
        assert len(faces) == count and all(face.vectors for face in faces)
        if count == 1 and eye == 122.5:
            assert faces[0].landmarks[0][int(vertical)] == (130.4 if weighted else 134.8)


def three_pass(first, second, weighted, check=lambda: None, *, offsets=(0,)):
    """Include half-scale global faces offset from upright x=1056."""
    global_row = [528, 5, 50, 50, 537.75, 19.75, 567.75, 19.75, 552.75, 29.75,
                  542.75, 44.75, 562.75, 44.75, .875]
    rows = []
    for dx in offsets:
        row = global_row.copy()
        for i in (0, 4, 6, 8, 10, 12):
            row[i] += dx/2
        rows.append(row)
    detector = Detector(rows, first, second)
    encoder = Encoder(*([[1, 0]] * (2 * (len(rows) + len(first) + len(second)))))
    result = session(detector, encoder, check=check, tiles=True, minimum_iou=.7, point_tolerance=.08,
                     weighted=weighted, long_edge=1152).analyze(panorama(2304))
    assert detector.calls[0][0] == (1152, 640)
    return result, encoder


@pytest.mark.parametrize("phase", ["before-read", "max_weight_matching", "milp"])
def test_cancel_active_assignment(monkeypatch, phase):
    """Cancel an unread graph or a dispatched solver before the child's failsafe."""
    from concurrent.futures import CancelledError
    import ctypes
    from ctypes import wintypes

    if phase == "milp":
        # Two copies of the conflict that requires reassignment to 1062.
        first = [shifted(1052), shifted(1062)] * 2
        second = [shifted(23), shifted(38)] * 2
        offsets = (0, 0)
    elif phase == "before-read":
        # A dense graph with over 64 KiB of edges alone.
        first = [shifted(1050+i/32) for i in range(80)]
        second = [shifted(26+i/32) for i in range(80)]
        offsets = ()
    else:
        first = [shifted(1050+i/8) for i in range(25)]
        second = [shifted(26+i/8) for i in range(25)]
        offsets = ()

    children = []
    pending_write = False

    class ObservedProcess(subprocess.Popen):
        """Require a real timed transfer attempt before cancelling the unread graph."""

        def communicate(self, input=None, timeout=None):
            nonlocal pending_write
            try:
                return super().communicate(input, timeout)
            except subprocess.TimeoutExpired:
                if input and len(input) > 65536 and not self.stdin.closed:
                    pending_write = True
                raise

    def observe(args, **kwargs):
        # The marker identifies the process actually running the solver,
        # which may differ from a Windows virtual environment launcher.
        script = """
import os, runpy, sys, threading
from pathlib import Path
def blocked(*args, **kwargs):
    marker = Path(sys.argv[2])
    marker.with_suffix(".tmp").write_text(str(os.getpid()))
    marker.with_suffix(".tmp").rename(marker)
    threading.Event().wait(15)  # Fail safely if the parent stops checking.
    marker.with_suffix(".expired").touch()
    raise AssertionError
if sys.argv[3] == 'before-read':
    blocked()
from gpu_accelerated_face_detection import _association as association
setattr(association if sys.argv[3] == 'milp' else association.nx, sys.argv[3], blocked)
runpy.run_module(sys.argv[1], run_name="__main__")
"""
        child = ObservedProcess([*args[:-2], "-c", script, args[-1], str(marker), phase], **kwargs)
        children.append(child)
        return child

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = None
    cancelled_at = None

    def check():
        nonlocal handle, cancelled_at
        if (phase != "before-read" or pending_write) and marker.exists():
            handle = wintypes.HANDLE(kernel.OpenProcess(0x100000, False, int(marker.read_text())))
            assert handle and kernel.WaitForSingleObject(handle, 0) == 258  # Still active.
            cancelled_at = monotonic()
            raise CancelledError

    with TemporaryDirectory() as directory, monkeypatch.context() as patch:
        marker = Path(directory) / "entered"
        patch.setattr(subprocess, "Popen", observe)
        try:
            result, encoder = three_pass(first, second, True, check, offsets=offsets)
            assert handle and kernel.WaitForSingleObject(handle, 2000) == 0
            assert monotonic() - cancelled_at < 2
            assert not marker.with_suffix(".expired").exists()
        finally:
            if handle:
                try:
                    # Keep scratch alive through natural expiry even on assertion failure.
                    assert kernel.WaitForSingleObject(handle, 20000) == 0
                finally:
                    kernel.CloseHandle(handle)
        assert result.status == "cancelled" and not hasattr(result, "observations")
        assert not encoder.aligned
        child, = children
        assert child.returncode != 0
        assert child.poll() is not None and child.stdin.closed and child.stdout.closed

    retry, _ = three_pass(first, second, True, offsets=offsets)
    assert retry.status == "ok", retry
    expected = [1049.5, 1060] * 2 if offsets else [row[0] for row in first]
    assert sorted(face.box[0] for face in retry.observations.values()) == sorted(expected)


@pytest.mark.parametrize("code,status,reason", [
    (4, "resource-limit", "analysis-parent-resource"),
    (635, "resource-limit", "analysis-memory"),
    (1816, "resource-limit", "analysis-parent-resource"),
    (1455, "resource-limit", "analysis-memory"),
    (None, "resource-limit", "analysis-memory"),
    (1450, "resource-limit", "analysis-parent-resource"),
    (5, "failed", "analysis-failed"),
])
def test_parent_pipe_failure(monkeypatch, code, status, reason):
    """A transfer failure belongs to the parent after killing and draining the child."""
    from unittest.mock import MagicMock

    child = MagicMock()
    error = OSError(errno.ENOMEM, "private") if code is None else OSError(0, "private", None, code)
    child.communicate.side_effect = [error, (b"", None)]
    launch = MagicMock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", launch)
    first, second = [shifted(1052), shifted(1062)] * 2, [shifted(23), shifted(38)] * 2
    result, encoder = three_pass(first, second, True, offsets=(0, 0))
    launch.assert_called_once()
    transfer, drain = child.communicate.call_args_list
    assert transfer.args[0]
    assert [name for name, *_ in child.method_calls][:3] == ["communicate", "kill", "communicate"]
    child.kill.assert_called_once_with()
    assert not drain.args and 0 < drain.kwargs["timeout"] <= 2
    assert (result.stage, result.status, result.reason) == ("analysis", status, reason)
    assert "private" not in repr(result) and not hasattr(result, "observations") and not encoder.aligned
    if code == 1455:
        monkeypatch.undo()
        retry, _ = three_pass(first, second, True, offsets=(0, 0))
        assert sorted(face.box[0] for face in retry.observations.values()) == [1049.5, 1049.5, 1060, 1060]


@pytest.mark.parametrize("origin,status,reason", [
    ("interrupt", None, None),
    ("async", "cancelled", "analysis-cancelled"),
    ("future", "cancelled", "analysis-cancelled"),
    ("memory", "resource-limit", "analysis-memory"),
    ("transport", "failed", "analysis-failed"),
])
def test_secondary_worker_cleanup_failure(monkeypatch, origin, status, reason):
    """A failed drain must preserve the outcome and leave unsettled pipes alone."""
    from asyncio import CancelledError as AsyncCancelledError
    from concurrent.futures import CancelledError
    from unittest.mock import MagicMock

    child = MagicMock()
    launch = MagicMock(return_value=child)
    monkeypatch.setattr(subprocess, "Popen", launch)
    original = {
        "interrupt": KeyboardInterrupt(), "async": AsyncCancelledError(), "future": CancelledError(),
        "memory": OSError(errno.ENOMEM, "private"), "transport": BrokenPipeError("private"),
    }[origin]
    cancelled = origin in ("interrupt", "async", "future")
    secondary = BrokenPipeError("private") if origin == "memory" else OSError(errno.ENOMEM, "private")
    child.communicate.side_effect = [
        subprocess.TimeoutExpired("worker", .05) if cancelled else original, secondary,
    ]
    if origin == "future":
        child.kill.side_effect = PermissionError("private")
    child.__exit__.side_effect = secondary
    child.stdout.close.side_effect = secondary

    def check():
        if cancelled and child.communicate.called:
            raise original

    def analyze():
        return three_pass([shifted(1052), shifted(1062)] * 2,
                          [shifted(23), shifted(38)] * 2, True, check, offsets=(0, 0))

    with pytest.warns(RuntimeWarning, match="worker cleanup") as warnings:
        if origin == "interrupt":
            with pytest.raises(KeyboardInterrupt) as caught:
                analyze()
            assert caught.value is original
        else:
            result, encoder = analyze()
            assert (result.status, result.reason) == (status, reason)
            assert not encoder.aligned and not hasattr(result, "observations")
            assert "private" not in repr(result)
    assert all("private" not in repr(item.message) for item in warnings)
    launch.assert_called_once()
    child.kill.assert_called_once_with()
    transfer, drain = child.communicate.call_args_list
    assert transfer.args[0] and not drain.args and 0 < drain.kwargs["timeout"] <= 2
    child.wait.assert_called_once()
    assert 0 < child.wait.call_args.kwargs["timeout"] <= 2
    child.__exit__.assert_not_called()
    child.stdout.close.assert_not_called()
    child.stdin.close.assert_not_called()


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, MemoryError])
def test_interrupted_drain_after_launcher_exit(monkeypatch, failure):
    """Keep both Windows transfer threads inside buffered I/O after launcher exit."""
    import sys
    from threading import Event
    from unittest.mock import Mock
    from gpu_accelerated_face_detection import _assignment_worker

    release = Event()
    reading, writing = Event(), Event()
    premature_closes = []
    original = KeyboardInterrupt()

    def hold(pipe, operation, entered):
        # Stall the raw call under the real buffer lock. Record a competing
        # close instead of letting a regression deadlock the test process.
        transfer = getattr(pipe.raw, operation)
        close = pipe.close

        def blocked(*args):
            entered.set()
            release.wait(10)
            return transfer(*args)

        def guarded_close():
            if not release.is_set():
                premature_closes.append(operation)
                raise RuntimeError("private")
            return close()

        patch.setattr(pipe.raw, operation, blocked)
        patch.setattr(pipe, "close", guarded_close)

    with (
        subprocess.Popen([sys.executable, "-I", "-B", "-c", "pass"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child,
        monkeypatch.context() as patch,
    ):
        assert child.wait(timeout=5) == 0
        hold(child.stdout, "readall", reading)
        hold(child.stdin, "write", writing)
        communicate = child.communicate

        def exchange(input=None, timeout=None):
            if input is None:
                raise failure("private")
            return communicate(input, timeout)

        def check():
            if child.communicate.called:
                assert reading.wait(2) and writing.wait(2)
                raise original

        patch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
        patch.setattr(child, "communicate", Mock(side_effect=exchange))
        try:
            with pytest.warns(RuntimeWarning, match="worker cleanup") as warnings:
                with pytest.raises(KeyboardInterrupt) as caught:
                    _assignment_worker._exchange(b"g" * 131072, check)
            assert caught.value is original and not premature_closes
            assert len(warnings) == 1 and "private" not in repr(warnings[0].message)
            transfer, drain = child.communicate.call_args_list
            assert transfer.args[0] and not drain.args and 0 < drain.kwargs["timeout"] <= 2
        finally:
            release.set()
            communicate(timeout=5)


@pytest.mark.parametrize("launcher_exited", [True, False])
def test_unsettled_worker_warning_as_error(monkeypatch, launcher_exited):
    """A launcher exit alone does not release a live worker's pipe locks."""
    from unittest.mock import MagicMock
    import warnings
    from gpu_accelerated_face_detection import _assignment_worker

    child = MagicMock()
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
    child.kill.side_effect = PermissionError("private")
    child.communicate.side_effect = subprocess.TimeoutExpired("private", 1)
    if not launcher_exited:
        child.wait.side_effect = subprocess.TimeoutExpired("private", 1)

    def check():
        if child.communicate.called:
            raise KeyboardInterrupt

    with warnings.catch_warnings(), pytest.raises(KeyboardInterrupt) as caught:
        warnings.simplefilter("error")
        _assignment_worker._exchange(b"graph", check)
    assert "private" not in repr(caught.value) and caught.value.__context__ is None
    child.kill.assert_called_once_with()
    assert child.communicate.call_count == 2
    child.wait.assert_called_once()
    child.stdout.close.assert_not_called()
    child.stdin.close.assert_not_called()


def test_worker_cleanup_warning_does_not_quote_caller_files():
    """Exercise Python's default stderr formatter outside pytest's warning capture."""
    script = """
from unittest.mock import patch
from gpu_accelerated_face_detection import _assignment_worker as worker

original = BrokenPipeError("private")
with patch.object(worker.subprocess, "Popen") as launch:
    launch.return_value.communicate.side_effect = original
    try:
        worker._exchange(b"graph", lambda: None)
    except BrokenPipeError as error:
        assert error is original
    else:
        raise AssertionError("lost transport error")
    launch.return_value.kill.assert_called_once_with()
"""
    with TemporaryDirectory() as directory:
        Path(directory, "assignment").write_text("private sentinel\n", encoding="utf-8")
        result = subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=directory,
                                capture_output=True, text=True, check=True)
    assert "RuntimeWarning: Assignment worker cleanup incomplete" in result.stderr
    assert "private" not in result.stderr


def test_worker_preserves_binary64_costs_and_tie_order():
    """A one-ULP difference breaks a tie in only one of two disjoint squares."""
    from gpu_accelerated_face_detection import _association, _assignment_worker

    def check():
        pass

    sources = [0] * 4 + [1] * 4
    matches = [{}, {}, {}, {}, {0: 28., 1: 28.}, {0: 28., 1: 28.},
               {2: 28., 3: 28.}, {2: 28., 3: 28.}]
    inline = _association._partition(sources, matches, (), check)
    # Penalise precisely the edge selected under a true tie.
    anchor, = [a for a in (2, 3) if 6 in inline[a]]
    matches[6][anchor] = math.nextafter(28., 29.)
    groups = _assignment_worker.solve(sources, matches, check)
    assert groups[0] == inline[0] and groups[1] == inline[1]
    assert groups[anchor] == [anchor, 7] and groups[5-anchor] == [5-anchor, 6]


@pytest.mark.parametrize("reply,status,reason", [
    (b"L", "resource-limit", "analysis-solver-limit"),
    (b"M", "resource-limit", "analysis-memory"),
    (b"F", "failed", "analysis-failed"),
    (bytes(8 * 9), "failed", "analysis-failed"),  # Truncated.
    (bytes(8 * 10), "failed", "analysis-failed"),  # Same-source peers.
    (struct.pack("<10Q", 0, 1, 0, 3, 4, 5, 2, 7, 8, 9), "failed", "analysis-failed"),  # Non-root.
    (struct.pack("<10Q", 0, 1, 0, 3, 4, 5, 0, 7, 8, 9), "failed", "analysis-failed"),  # Outside tolerance.
])
def test_invalid_worker_reply_is_atomic(monkeypatch, reply, status, reason):
    """Never fall back to a preliminary partition on an invalid reply."""
    from gpu_accelerated_face_detection import _assignment_worker

    monkeypatch.setattr(_assignment_worker, "_exchange", lambda *_: reply)
    result, encoder = three_pass([shifted(1052), shifted(1062)] * 2,
                                 [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
    assert (result.status, result.reason) == (status, reason)
    assert not hasattr(result, "observations") and not encoder.aligned


@pytest.mark.parametrize("error,status,reason", [
    (OSError(errno.ENOMEM, "private"), "resource-limit", "analysis-memory"),
    (OSError(errno.EMFILE, "private"), "resource-limit", "analysis-launch-resource"),
    (OSError(errno.ENFILE, "private"), "resource-limit", "analysis-launch-resource"),
    (OSError(0, "private", None, 4), "resource-limit", "analysis-launch-resource"),
    (OSError(errno.EINTR, "private"), "failed", "analysis-failed"),
    *((OSError(0, "private", None, code), "resource-limit", "analysis-memory")
      for code in (8, 14, 635, 1451, 1452, 1453, 1454, 1455)),
    (OSError(0, "private", None, 1816), "resource-limit", "analysis-launch-resource"),
    (OSError(0, "private", None, 1450), "resource-limit", "analysis-launch-resource"),
    (OSError(0, "private", None, 2), "unavailable", "dependency-unavailable"),
    (OSError(0, "private", None, 126), "unavailable", "dependency-unavailable"),
    (OSError(0, "private", None, 127), "unavailable", "dependency-unavailable"),
    (OSError(0, "private", None, 5), "failed", "analysis-failed"),
])
def test_assignment_launch_failure(monkeypatch, error, status, reason):
    """Inject process creation failure without exhausting the machine's resources."""
    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "Popen", refuse)
    result, encoder = three_pass([shifted(1052), shifted(1062)] * 2,
                                 [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
    assert (result.stage, result.status, result.reason) == ("analysis", status, reason)
    assert "private" not in repr(result) and not hasattr(result, "observations") and not encoder.aligned


@pytest.mark.parametrize("phase,code,status,reason", [
    ("import", 4, "resource-limit", "analysis-worker-resource"),
    ("partition", None, "resource-limit", "analysis-worker-resource"),
    ("import", 1455, "resource-limit", "analysis-memory"),
    ("partition", 14, "resource-limit", "analysis-memory"),
    ("import", 1450, "resource-limit", "analysis-worker-resource"),
    ("partition", 1450, "resource-limit", "analysis-worker-resource"),
    ("import", 5, "failed", "analysis-failed"),
    ("partition", 1117, "failed", "analysis-failed"),
    ("import", "module", "unavailable", "runtime-unavailable"),
    ("partition", "module", "unavailable", "runtime-unavailable"),
    ("import", "file", "unavailable", "dependency-unavailable"),
    ("partition", "file", "unavailable", "dependency-unavailable"),
    ("import", 126, "unavailable", "dependency-unavailable"),
    ("partition", 127, "unavailable", "dependency-unavailable"),
    *((phase, code, "unavailable", "dependency-unavailable")
      for phase, code in product(("import", "partition"), (182, 1157))),
])
def test_assignment_worker_failure(monkeypatch, phase, code, status, reason):
    """Interrupt SciPy import or the solve inside the isolated worker."""
    launch = subprocess.Popen
    script = f"""
import errno, runpy, sys
def refuse(*args):
    code = {code!r}
    if code == "module":
        raise ImportError("private")
    if code == "file":
        raise FileNotFoundError("private")
    if code is None:
        raise OSError(errno.ENFILE, "private")
    raise OSError(0, "private", None, code)
if {phase!r} == "import":
    class FailImport:
        def find_spec(self, name, *args):
            if name == "scipy":
                refuse()
    sys.meta_path.insert(0, FailImport())
else:
    from gpu_accelerated_face_detection import _association
    _association._partition = refuse
runpy.run_module(sys.argv[1], run_name="__main__")
"""

    def inject(args, **kwargs):
        return launch([*args[:-2], "-c", script, args[-1]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", inject)
    result, encoder = three_pass([shifted(1052), shifted(1062)] * 2,
                                 [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
    assert result == analysis.AnalysisFailure(
        operation="analyze", token=REQUEST.token, profile=REQUEST.profile, photo=REQUEST.photo,
        stage="analysis", status=status, reason=reason,
    )
    assert "private" not in repr(result) and not encoder.aligned
    if phase == "import" and code == "module":
        monkeypatch.setattr(subprocess, "Popen", launch)
        retry, _ = three_pass([shifted(1052), shifted(1062)] * 2,
                              [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
        assert retry.status == "ok" and len(retry.observations) == 4


@pytest.mark.parametrize("phase,prior,code,exit_code,reason", [
    ("write", None, 4, 0x20474652, "analysis-worker-resource"),
    ("write", None, None, 0x2047464D, "analysis-memory"),
    ("prefix", None, 1816, 0x20474652, "analysis-worker-resource"),
    ("flush", None, 635, 0x2047464D, "analysis-memory"),
    ("short", None, None, 0x20474646, "analysis-failed"),
    ("flush", None, 5, 0x20474646, "analysis-failed"),
    ("write", None, 2, 0x20474646, "analysis-failed"),
    ("write", "M", 1816, 0x2047464D, "analysis-memory"),
    ("flush", "R", 635, 0x20474652, "analysis-worker-resource"),
    ("write", "L", 635, 0x2047464C, "analysis-solver-limit"),
    ("flush", "F", 635, 0x20474646, "analysis-failed"),
    ("write", "I", 1816, 0x20474649, "runtime-unavailable"),
    ("flush", "D", 635, 0x20474644, "dependency-unavailable"),
    ("success", None, None, 0, None),
])
def test_assignment_reply_delivery(monkeypatch, phase, prior, code, exit_code, reason):
    """Observe the real child and caller even when valid bytes precede a late failure."""
    script = f"""
import errno, os, runpy, sys
from gpu_accelerated_face_detection import _association, _session
phase, prior, code = {phase!r}, {prior!r}, {code!r}
if prior:
    def refuse(*args):
        raise dict(M=MemoryError(), R=OSError(0, "private", None, 1816),
                   L=_session._SolverLimit(), F=ValueError(),
                   I=ModuleNotFoundError("private"), D=FileNotFoundError("private"))[prior]
    _association._partition = refuse
out = sys.stdout
def fail():
    if code is None:
        raise OSError(errno.ENOMEM, "private")
    raise OSError(0, "private", None, code)
class Reply:
    written = False
    @property
    def buffer(self):
        return self
    def write(self, data):
        if self.written or (data != prior.encode() if prior else len(data) != 80):
            os._exit(99)  # Reject retries and unexpected solver results.
        self.written = True
        if phase == "write":
            fail()
        if phase in ("prefix", "short"):
            count = out.buffer.write(data[:8])
            out.buffer.flush()
            if phase == "prefix":
                fail()
            return count
        return out.buffer.write(data)
    def flush(self):
        out.buffer.flush()
        if self.written and phase == "flush":
            fail()  # Also fails on any interpreter shutdown retry.
sys.stdout = Reply()
runpy.run_module(sys.argv[1], run_name="__main__")
"""
    launch = subprocess.Popen
    children = []

    def inject(args, **kwargs):
        child = launch([*args[:-2], "-c", script, args[-1]], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", inject)
    result, encoder = three_pass([shifted(1052), shifted(1062)] * 2,
                                 [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
    child, = children
    assert child.stdin.closed and child.stdout.closed
    if reason is None:
        assert result.status == "ok"
        assert sorted(face.box[0] for face in result.observations.values()) == [1049.5, 1049.5, 1060, 1060]
    else:
        status = "failed" if reason == "analysis-failed" else "resource-limit"
        if reason.endswith("-unavailable"):
            status = "unavailable"
        assert (result.stage, result.status, result.reason) == ("analysis", status, reason)
        assert "private" not in repr(result) and not hasattr(result, "observations") and not encoder.aligned
    assert child.returncode == exit_code


@pytest.mark.parametrize("code,status,reason", [
    *((code, "resource-limit", "analysis-memory") for code in (
        0xC000012D, 0xC000012D - 2**32, 0xC0000017, 0xC0000007, 0xC000012C, 0xC00000A1, 0xC00002C8,
    )),
    (0xC000009A, "resource-limit", "analysis-worker-resource"),
    (0xC0000044, "resource-limit", "analysis-worker-resource"),
    *((code, "unavailable", "dependency-unavailable") for code in (
        0xC0000135, 0xC0000138, 0xC0000139, 0xC0000139 - 2**32,
    )),
    *((code, "failed", "analysis-failed") for code in (
        4, 8, 14, 120, 126, 127, 182, 635, 1157, 1816, 0x20474650, 0xC0000005,
    )),
])
def test_assignment_loader_exit(monkeypatch, code, status, reason):
    """A loader can terminate before Python can send any reply."""
    from unittest.mock import MagicMock

    child = MagicMock(returncode=code)
    child.communicate.return_value = b"", None
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: child)
    result, encoder = three_pass([shifted(1052), shifted(1062)] * 2,
                                 [shifted(23), shifted(38)] * 2, True, offsets=(0, 0))
    child.communicate.assert_called_once()
    assert (result.status, result.reason) == (status, reason)
    assert not hasattr(result, "observations") and not encoder.aligned


def test_tiled_single_source_skips_graph(monkeypatch):
    """Keep every overlapping proposal in canonical order without a same-pass sweep."""
    from gpu_accelerated_face_detection import _association

    sweeps = []
    comparisons = 0
    sweep, compatible = _association._prior_matches, _association._compatible

    def observe_sweep(faces, settings, check):
        sweeps.append(len(faces))
        return sweep(faces, settings, check)

    def compare(*args):
        nonlocal comparisons
        comparisons += 1
        return compatible(*args)

    monkeypatch.setattr(_association, "_prior_matches", observe_sweep)
    monkeypatch.setattr(_association, "_compatible", compare)
    scores = [i/1024 for i in range(1000)]
    rows = [[*FACE[:4], *([math.nan] * 10), score] for score in scores]
    caller = session(Detector(rows, []), Encoder(), tiles=True, minimum_iou=.7, point_tolerance=.08)
    result = caller.analyze(REQUEST)
    assert result.status == "ok", result
    assert [face.score for face in result.observations.values()] == scores[::-1]
    empty = caller.analyze(REQUEST)
    assert empty.status == "ok" and not empty.observations
    tile = tiled([], [shifted(36), shifted(26)])
    assert [face.box[0] for face in tile.observations.values()] == [1050, 1060]
    assert (sweeps, comparisons) == ([], 0)

    mixed = tiled([shifted(1050)], [shifted(26)])
    assert len(mixed.observations) == 1
    assert sweeps == [2] and comparisons == 1


@pytest.mark.parametrize("overlap,complete", [(False, False), (True, False), (True, True)])
def test_mixed_tile_sweeps_only_cross_pass_candidates(monkeypatch, overlap, complete):
    """A second pass adds only its own overlaps, even across a dense first pass."""
    from gpu_accelerated_face_detection import _association

    compatible = _association._compatible
    same = cross = 0

    def compare(a, b, *limits):
        nonlocal same, cross
        if a.source == b.source:
            same += 1
        else:
            cross += 1
        return compatible(a, b, *limits)

    monkeypatch.setattr(_association, "_compatible", compare)
    base = shifted(1050) if overlap else FACE
    points = base[4:-1] if complete else [math.nan] * 10
    rows = [[*base[:4], *points, i/1024] for i in range(1000)]
    result = tiled(rows, [shifted(26 if overlap else 300, 1.)])
    assert result.status == "ok", result
    observations = list(result.observations.values())
    if overlap:
        assert [face.score for face in observations] == [1.] + [i/1024 for i in reversed(range(999))]
        assert observations[0].landmarks is not None
    else:
        assert [face.box[0] for face in observations] == [10] * 1000 + [1324]
    assert (same, cross) == (0, 1000 if overlap else 0)


def interval_visits(monkeypatch, expected):
    """Observe peers before any filtering and stop a quadratic regression early."""
    from gpu_accelerated_face_detection import _association

    visits = []
    overlapping = _association._ActiveIntervals.overlapping

    def observe(*args):
        for peer in overlapping(*args):
            visits.append(peer)
            if len(visits) > expected:
                pytest.fail(f"Interval search visited more than {expected} peers")
            yield peer

    monkeypatch.setattr(_association._ActiveIntervals, "overlapping", observe)
    return visits


@pytest.mark.parametrize("vertical,reverse", list(product([False, True], repeat=2)))
@pytest.mark.parametrize("missing", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("gap", [0, 2**-17])
def test_fp32_tile_bands(monkeypatch, vertical, reverse, missing, gap):
    """Touching or disjoint boxes must not visit peers even inside an FP32 half-step."""
    visits = interval_visits(monkeypatch, 1)
    n = 1000 if gap and not (vertical or reverse or any(missing)) else 4
    tiles = []
    bands = [(1000, 100-gap), (1100, 100)]
    if reverse:
        bands.reverse()
    for x, (y, h), absent in zip((1050, 26), bands, missing):
        row = shifted(x)
        row[1], row[3] = y, h
        row[5:14:2] = [y+20, y+20, y+50, y+80, y+80]
        # A real seam match elsewhere must survive either row order. The
        # two local FP32 x coordinates round differently after translation.
        seam = shifted(x+.1)
        if absent:
            row[4] = seam[4] = math.nan
        rows = [orient(row, vertical)] * n + [orient(seam, vertical)]
        tiles.append(rows[::-1] if reverse else rows)

    width, height = (1280, 2304) if vertical else (2304, 1280)
    request = replace(REQUEST, width=width, height=height, rgb=bytes(width*height*3))
    encoder = Encoder(*([[1, 0]] * (4*n+2)))
    result = session(Detector([], *tiles), encoder, tiles=True, minimum_iou=.7,
                     point_tolerance=.08).analyze(request)
    assert result.status == "ok", result
    faces = list(result.observations.values())
    assert len(visits) == 1 and len(faces) == 2*n+1
    axis = int(not vertical)
    for (y, h), absent in zip(bands, missing):
        band = [face for face in faces if face.box[axis::2] == (y, y+h)]
        assert len(band) == n and all(bool(face.vectors) != absent for face in band)
    match, = [face for face in faces if face.box[axis] == 10]
    assert bool(match.vectors) != all(missing)


def test_fp32_mixed_checkerboard(monkeypatch):
    """Interleave complete and incomplete rows at touching corners of native tiles."""
    interval_visits(monkeypatch, 0)
    tiles = []
    for x, heights in [(1050, (1000, 1100)), (26, (1100, 1000))]:
        rows = []
        for left, top in zip((x, x+100), heights):
            row = shifted(left)
            row[1] = top
            row[5:14:2] = [top+20, top+20, top+50, top+80, top+80]
            rows.extend([row, [*row[:4], *([math.nan] * 10), .5]])
        # Nominal boxes coincide almost entirely, but the adjacent FP32 y
        # positions share only a midpoint. One row lacks points.
        near = shifted(x)
        if x == 26:
            near[1], near[4] = 10+2**-20, math.nan
        tiles.append(rows*8 + [near])
    result = tiled(*tiles)
    assert result.status == "ok", result
    assert len(result.observations) == 66
    assert sum(bool(face.vectors) for face in result.observations.values()) == 33


@pytest.mark.parametrize("layout", ["horizontal", "vertical", "checkerboard", "shared"])
def test_disjoint_tile_search_work(layout):
    """Doubling proposals in disjoint bands or checkerboards must avoid a pairwise scan."""
    from gpu_accelerated_face_detection._association import _prior_matches
    from gpu_accelerated_face_detection._detection import Detection

    comparisons = 0

    class Coordinate(Fraction):
        # Count actual endpoint comparisons, including rejects before _compatible.
        def __lt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

        def __le__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__le__(other)

        def __gt__(self, other):
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    def proposal(source, x, y):
        box = tuple(map(Coordinate, (x, y, x+1, y+1)))
        return Detection(box, ((x, y),)*5, .5, source)

    def work(n):
        nonlocal comparisons
        if layout in ("horizontal", "vertical"):
            offset = (2, 0) if layout == "horizontal" else (0, 2)
            a, b = [proposal(1, 0, 0)]*n, [proposal(2, *offset)]*n
        else:
            a = [proposal(1, 0, 0), proposal(1, 2, 2)]*(n//2)
            b = [proposal(2, 0, 2), proposal(2, 2, 0)]*(n//2)
            if layout == "shared":
                a.append(proposal(1, 4, 1))
                b.append(proposal(2, 4, 1))
        faces = sorted(a+b, key=lambda face: (face.source, face.box))
        settings = analysis.ReferenceSettings(tiles=True, minimum_iou=.7, point_tolerance=.08)
        comparisons = 0
        matches = _prior_matches(faces, settings, lambda: None)
        assert [(i, peers) for i, peers in enumerate(matches) if peers] == (
            [(2*n+1, {n: 0.})] if layout == "shared" else []
        )
        return comparisons

    # Allow logarithmic index overhead, but distinguish quadratic growth (~4x).
    assert work(128) < 3 * work(64)


def test_sweep_matches_exhaustive_geometry(monkeypatch):
    """Exercise exact cell overlap, strict contact, expiration and repeated sources."""
    from gpu_accelerated_face_detection import _association
    from gpu_accelerated_face_detection._detection import Detection, associate

    settings = analysis.ReferenceSettings(tiles=True, minimum_iou=.7, point_tolerance=.08)
    step = Fraction(1, 2**60)

    def proposal(source, x, y, complete):
        box = (x, y, x+step, y+step)
        cells = tuple((v-step, v+step) for v in (x, y, step, step))
        return Detection(box, ((x, y),)*5 if complete else None, .5, source, cells)

    faces = [proposal(source, 1+x*step, 1+y*step, complete)
             for source, complete in enumerate((True, False, True))
             for x, y in ((0, 0), (0, 1), (0, 2), (1, 0), (2, 1), (4, 4))]
    faces.extend(replace(proposal(3, 1, 1, complete), intervals=()) for complete in (False, True))
    compatible = _association._compatible
    expected = [{} for _ in faces]
    candidates = []
    for i, j in combinations(range(len(faces)), 2):
        a, b = faces[i], faces[j]
        # Complete boxes have side step. Only a missing landmark makes the
        # wider position cells (side 2*step) relevant to compatibility.
        side = step
        if a.landmarks is None or b.landmarks is None:
            side = 2*step if a.intervals and b.intervals else 0
        if a.source != b.source and all(abs(u-v) < side for u, v in zip(a.box[:2], b.box[:2])):
            candidates.append((i, j))
        if compatible(a, b, Fraction(7, 10), Fraction(2, 25)):
            expected[j][i] = _association._distance(a, b)

    visited = []

    def compare(a, b, *limits):
        visited.append(tuple(sorted((faces.index(a), faces.index(b)))))
        return compatible(a, b, *limits)

    with monkeypatch.context() as patch:
        patch.setattr(_association, "_compatible", compare)
        peers = interval_visits(patch, len(candidates))
        assert _association._prior_matches(faces, settings, lambda: None) == expected
    assert sorted(visited) == candidates
    assert len(peers) == len(candidates)
    two_passes = [face for face in faces if face.source < 2]
    original = list(associate(two_passes, settings, lambda: None))
    shuffled = two_passes[::2] + two_passes[1::2]
    assert list(associate(shuffled, settings, lambda: None)) == original


@pytest.mark.parametrize("incomplete", [False, True])
def test_cancel_during_cross_pass_sweep(monkeypatch, incomplete):
    """Honor cancellation between live peers before any crop is encoded."""
    from concurrent.futures import CancelledError
    from gpu_accelerated_face_detection import _association

    compatible = _association._compatible
    compared = 0

    def compare(*args):
        nonlocal compared
        compared += 1
        return compatible(*args)

    def check():
        if compared:
            raise CancelledError

    monkeypatch.setattr(_association, "_compatible", compare)
    second = shifted(28)
    if incomplete:
        second[4] = math.nan
    first = [shifted(1052), shifted(1052)] if incomplete else [shifted(1050), shifted(1051)]
    detector = Detector([], first, [second])
    encoder = Encoder()
    caller = session(detector, encoder, check, tiles=True, minimum_iou=.7, point_tolerance=.08)
    result = caller.analyze(panorama(2304))
    assert result.status == "cancelled" and not hasattr(result, "observations")
    assert compared == 1 and not encoder.aligned


def test_tiled_single_source_checks_between_proposals():
    """Interrupt even a graph-free traversal after its first yield."""
    from concurrent.futures import CancelledError
    from gpu_accelerated_face_detection._detection import Detection, associate

    cancelled = False

    def check():
        if cancelled:
            raise CancelledError

    settings = analysis.ReferenceSettings(tiles=True, minimum_iou=.7, point_tolerance=.08)
    face = Detection((10, 5, 100, 105), None, .875, 1)
    faces = associate([face, face], settings, check)
    assert next(faces) == face
    cancelled = True
    with pytest.raises(CancelledError):
        next(faces)


def test_isolated_proposals_do_not_start_worker(monkeypatch):
    """Two large passes need only linear star selection and isolated observations."""
    def unexpected(*args, **kwargs):
        pytest.fail("no substantial assignment")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    result = tiled([shifted(1050+i/16) for i in range(50)], [shifted(26)] + [shifted(300)] * 50)
    assert result.status == "ok" and len(result.observations) == 100


@pytest.mark.parametrize("event", ["import-failure", "interrupt", "cancel-on-return"])
def test_assignment_worker_lifetime(monkeypatch, event):
    """Settle startup failure or interruption and discard even a completed late reply."""
    from concurrent.futures import CancelledError

    children = []
    launch = subprocess.Popen

    def observe(args, **kwargs):
        if event == "import-failure":
            args = [*args[:-1], "gpu_accelerated_face_detection._absent"]
        child = launch(args, **kwargs)
        children.append(child)
        return child

    def check():
        if children:
            if event == "interrupt":
                raise KeyboardInterrupt
            if event == "cancel-on-return" and children[0].returncode == 0:
                raise CancelledError

    monkeypatch.setattr(subprocess, "Popen", observe)
    detector = Detector([], [shifted(1050)] * 25, [shifted(26)] * 25)
    encoder = Encoder()
    caller = session(detector, encoder, check, tiles=True, minimum_iou=.7, point_tolerance=.08)
    if event == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            caller.analyze(panorama(2304))
    else:
        result = caller.analyze(panorama(2304))
        assert result.status == ("failed" if event == "import-failure" else "cancelled")
        assert not hasattr(result, "observations")
    child, = children
    assert child.poll() is not None and child.stdin.closed and child.stdout.closed
    assert (child.returncode == 0) == (event == "cancel-on-return")
    assert not encoder.aligned


@pytest.mark.parametrize("n", [2, 4, 8])
def test_incompatible_tiles_certify_global_group_count(monkeypatch, n):
    """All 2n tile proposals need separate groups despite n shared global neighbours."""
    from gpu_accelerated_face_detection import _association

    solve = _association.milp
    sizes = []

    def record(costs, **kwargs):
        sizes.append(kwargs["constraints"].A.shape)
        return solve(costs, **kwargs)

    offsets = [i/16 for i in range(n)]
    # Keep solver instrumentation in this interpreter across workload sizes.
    monkeypatch.setattr(_association, "_needs_worker", lambda *_: False)
    monkeypatch.setattr(_association, "milp", record)
    result, encoder = three_pass([shifted(1050+dx, .95) for dx in offsets],
                                 [shifted(38+dx) for dx in reversed(offsets)], False, offsets=offsets)
    assert result.status == "ok", result
    assert sorted(face.box[0] for face in result.observations.values()) == [
        left+dx for left in (1050, 1062) for dx in offsets
    ]
    assert len(encoder.aligned) == 2*n
    assert sizes == []


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("swap", [False, True])
def test_one_bridge_certifies_tile_group_count(monkeypatch, n, swap):
    """Only the bridge can share a tile pair. It joins the nearest left face and global."""
    from gpu_accelerated_face_detection import _association

    solve = _association.milp
    calls = 0
    matching = _association.maximum_bipartite_matching
    edge_counts = []

    def record_graph(graph, **kwargs):
        edge_counts.append(graph.nnz)
        return matching(graph, **kwargs)

    def record(*args, **kwargs):
        nonlocal calls
        calls += 1
        return solve(*args, **kwargs)

    monkeypatch.setattr(_association, "_needs_worker", lambda *_: False)
    monkeypatch.setattr(_association, "maximum_bipartite_matching", record_graph)
    monkeypatch.setattr(_association, "milp", record)
    left = [1050+i/n for i in range(n)]
    right = [1056] + [1062+i/n for i in range(n-1)]
    first, second = (right, left) if swap else (left, right)
    result, encoder = three_pass([shifted(x) for x in first],
                                 [shifted(x-1024) for x in second], True)
    assert result.status == "ok", result
    # Each detector reports FP32 locations relative to its own window.
    a = [float(np.float32(x)) for x in first]
    b = [1024+float(np.float32(x-1024)) for x in second]
    near, far = (b, a) if swap else (a, b)
    expected = near[:-1] + [(near[-1]+2*1056)/3] + far[1:]
    assert sorted(face.box[0] for face in result.observations.values()) == expected
    assert len(encoder.aligned) == 2*n-1
    assert calls == 0
    # In swapped order the reverse independent set already proves the count.
    assert edge_counts == ([] if swap else [n])


@pytest.mark.parametrize("last,expected", [(1056, [1054]), (1062, [1053, 1062])])
def test_three_pass_fusion_requires_every_member(last, expected):
    """At half scale the global face matches both tiles, which may disagree by 12px."""
    result, encoder = three_pass([shifted(1050)], [shifted(last-1024)], True)
    assert [face.box[0] for face in result.observations.values()] == expected
    assert len(encoder.aligned) == len(expected)


@pytest.mark.parametrize("reverse_first", [False, True])
@pytest.mark.parametrize("reverse_second", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("left,suppressed,fused", [
    (1047, [1052, 1056], [1049.5, 1060]),
    (1044, [1052, 1056], [1048, 1060]),
    (1043, [1043, 1056, 1062], [1043, 1054, 1062]),
    (1048, [1056, 1062], [1052, 1062]),
])
def test_third_pass_can_revise_an_earlier_pair(left, suppressed, fused, weighted,
                                               reverse_first, reverse_second):
    """1044..1047 can join 1052 only if the global detection moves to both 1062s."""
    first = [shifted(1052), shifted(1062)]
    second = [shifted(left-1024), shifted(38)]
    if reverse_first:
        first.reverse()
    if reverse_second:
        second.reverse()
    result, encoder = three_pass(first, second, weighted)
    assert result.status == "ok"
    faces = sorted(result.observations.values(), key=lambda face: face.box)
    expected = fused if weighted else suppressed
    assert [face.box[0] for face in faces] == expected
    assert [face.landmarks[0][0] for face in faces] == [x+20 for x in expected]
    assert len(encoder.aligned) == len(expected)


@pytest.mark.parametrize("index", [0, 2])
@pytest.mark.parametrize("delta", [2**-23, 2**-10])
def test_joint_reassignment_preserves_distinct_costs(index, delta):
    """The second tile needs the centre, so the first must take the nearer side."""
    def row(x, y, score):
        return [x, y, 100, 100, x+30, y+30, x+70, y+30, x+50, y+50,
                x+35, y+70, x+65, y+70, score]

    sides = [row(1050, 1, .8), row(1054, 4, .8), row(1058, 1, .8)]
    sides[index][1] += delta
    global_rows = [[*(v/2 for v in face[:4]), *(v/2-.25 for v in face[4:14]), face[-1]]
                   for face in sides]
    detector = Detector(global_rows, [row(1054, 1, .95)], [row(30, 7, .95)])
    encoder = Encoder(*([[1, 0]] * 10))
    result = session(detector, encoder, tiles=True, minimum_iou=.7, point_tolerance=.045,
                     long_edge=1152).analyze(panorama(2304))
    assert result.status == "ok" and len(result.observations) == 3
    survivor = min(result.observations.values(), key=lambda face: face.score)
    x = sides[index][0]
    assert survivor.box == (x, 1+delta, x+100, 101+delta)
    assert survivor.landmarks[0] == (x+30, 31)


@pytest.mark.parametrize("farther", [0, 2])
@pytest.mark.parametrize("near,far,centre", [
    (28., math.nextafter(28., 29.), 21.),
    (255., 256., 255.),  # Three low bytes carry into the next digit.
])
def test_joint_clique_against_exact_partitions(farther, near, far, centre):
    """Two later passes must share the centre, leaving a strict choice for pass one."""
    from gpu_accelerated_face_detection._association import _joint_groups

    sources = (0, 0, 0, 1, 2, 3)
    matches = [{}, {}, {}, {0: near, 1: centre, 2: near}, {1: centre}, {1: centre, 4: 0.}]
    matches[3][farther] = far

    def objective(anchors):
        return len(set(anchors)), sum(Fraction(matches[i][a])
                                     for i, a in enumerate(anchors) if a != i)

    # Each member either opens its own group or joins an earlier neighbour.
    # Within each group every two members must also be neighbours.
    choices = [[i, *edges] for i, edges in enumerate(matches)]
    expected = min(objective(roots) for roots in product(*choices)
                   if all(roots[a] == a for a in roots)
                   and all(roots[i] != roots[j] or i in matches[j]
                           for i, j in combinations(range(len(sources)), 2)))
    groups = _joint_groups(range(len(sources)), sources, matches, 4, lambda: None)
    assert groups[1] == [1, 4, 5]
    actual = {i: a for a, group in groups.items() for i in group}
    assert objective([actual[i] for i in range(len(sources))]) == expected


@pytest.mark.parametrize("stage", ["count", "cost"])
def test_joint_conflict_separates_every_common_anchor(monkeypatch, stage):
    """The two incompatible peers must split even though both prefer anchor zero."""
    from gpu_accelerated_face_detection import _association

    sources = (0, 0, 1, 2)
    matches = [{}, {}, {0: 0., 1: 513.}, {0: 0., 1: 256.}]
    solve = _association.milp
    objectives = []

    def choose_count_tie(costs, **kwargs):
        # Select a specific two-group relaxation optimum. Only in the cost
        # case is it already a clique partition before minimising displacement.
        if not objectives:
            upper = kwargs["bounds"].ub.copy()
            # Share anchor 1 or split. The cost objective will try to
            # share anchor 0 unless the first cut already excludes it.
            upper[3 if stage == "count" else 4] = 0
            upper[6] = 0
            kwargs["bounds"] = _association.Bounds(0, upper)
        objectives.append((len(costs), sum(costs)))
        return solve(costs, **kwargs)

    monkeypatch.setattr(_association, "milp", choose_count_tie)
    groups = _association._joint_groups(range(4), sources, matches, 3, lambda: None)
    assert groups == {0: [0, 2], 1: [1, 3]}
    # Eight assignments, four labels, one pair bit, two digits and a carry.
    # The cost conflict must be resolved before fixing the high digit.
    retry = (13, 4) if stage == "count" else (15, 1)
    assert objectives == [(12, 4), retry, (16, 1), (16, 1)]


def test_joint_solver_only_receives_the_unresolved_component(monkeypatch):
    """A second seam pair and an isolated bystander require no extra variables."""
    from gpu_accelerated_face_detection import _association

    solve = _association.milp
    sizes = []

    def record(costs, **kwargs):
        sizes.append(len(costs))
        return solve(costs, **kwargs)

    monkeypatch.setattr(_association, "milp", record)
    result, _ = three_pass([shifted(1052), shifted(1062), shifted(1160), shifted(200)],
                           [shifted(23), shifted(38), shifted(136)], True)
    assert sorted(face.box[0] for face in result.observations.values()) == [200, 1049.5, 1060, 1160]
    # Five possible anchors, five compatible edges, five labels and one cost digit.
    assert sizes == [15, 16]


@pytest.mark.parametrize("status", ["failed", "resource-limit", "cancelled", "solver-limit", "overflow"])
@pytest.mark.parametrize("stage", [1, 2])
def test_joint_assignment_failure_is_atomic(monkeypatch, status, stage):
    """A failed or interrupted solver must not publish the preliminary groups."""
    from concurrent.futures import CancelledError
    from gpu_accelerated_face_detection import _association

    solve = _association.milp
    called = 0

    def interrupt(*args, **kwargs):
        nonlocal called
        called += 1
        if called != stage:
            return solve(*args, **kwargs)
        if status == "resource-limit":
            raise MemoryError
        if status == "overflow":
            raise OverflowError
        result = solve(*args, **kwargs)
        if status == "solver-limit":
            result.status = 1
            result.success = False
        if status == "failed":
            result.success = False
        return result

    def check():
        if called == stage and status == "cancelled":
            raise CancelledError

    monkeypatch.setattr(_association, "milp", interrupt)
    result, encoder = three_pass([shifted(1052), shifted(1062)], [shifted(23), shifted(38)], True, check)
    expected = "resource-limit" if status in ("solver-limit", "overflow") else status
    assert called == stage and result.status == expected and not hasattr(result, "observations")
    if status in ("solver-limit", "overflow"):
        assert result.reason == "analysis-solver-limit"
    if status == "resource-limit":
        assert result.reason == "analysis-memory"
    assert not encoder.aligned


@pytest.mark.parametrize("change", [.25, 1.])
def test_joint_assignment_rejects_invalid_cost_witness(monkeypatch, change):
    """Even a nominally successful solver must satisfy the exact digit equation."""
    from gpu_accelerated_face_detection import _association

    solve = _association.milp
    calls = 0

    def corrupt(costs, **kwargs):
        nonlocal calls
        result = solve(costs, **kwargs)
        calls += 1
        if calls == 2:
            result.x[-1] += change
            result.fun += change
        return result

    monkeypatch.setattr(_association, "milp", corrupt)
    result, encoder = three_pass([shifted(1052), shifted(1062)], [shifted(23), shifted(38)], True)
    assert calls == 2 and result.status == "failed" and not hasattr(result, "observations")
    assert not encoder.aligned


@pytest.mark.parametrize("passes", [
    ((56,), (52, 62), (47, 62)),
    ((56,), (52, 62), (43, 62)),
    ((56,), (52, 62), (47, 62), (46, 65)),
    ((56, 61), (52, 62), (47, 62), (50, 58, 65)),
    ((47, 62), (52, 62), (56,)),
])
def test_minimum_count_against_small_valid_subsets(passes):
    """Independently enumerate partitions of translated 100px faces at 8px tolerance."""
    from gpu_accelerated_face_detection._detection import Detection, associate

    positions = [(source, x) for source, rows in enumerate(passes) for x in rows]

    def minimum(remaining):
        if not remaining:
            return 0
        # All shifts up to eight also pass .7 IoU. Larger shifts fail the points.
        best = len(remaining)
        head, *rest = sorted(remaining)
        for size in range(len(passes)):
            for others in combinations(rest, size):
                group = (head, *others)
                sources, xs = zip(*group)
                if len(set(sources)) == len(group) and max(xs) - min(xs) <= 8:
                    best = min(best, 1 + minimum(remaining.difference(group)))
        return best

    settings = analysis.ReferenceSettings(tiles=True, minimum_iou=.7, point_tolerance=.08)
    faces = [Detection((x, 10, x+100, 110), tuple(zip(shifted(x)[4:14:2], shifted(x)[5:14:2])),
                       .875, source) for source, x in positions]
    assert len(list(associate(faces, settings, lambda: None))) == minimum(set(positions))


@pytest.mark.parametrize("column", [4, 10])
@pytest.mark.parametrize("delta", [0, .00003])
def test_order_before_native_rounding_keeps_other_faces(column, delta):
    """FP32 at x=1090 masks a reversed pair. Truly vertical pairs remain usable."""
    row = shifted(26)
    row[column:column+4] = [66+delta, 40, 66, 55]
    result = tiled([shifted(100)], [row])
    assert result.status == "ok"
    good, candidate = sorted(result.observations.values(), key=lambda face: face.box)
    assert good.vectors and candidate.box == (1050, 10, 1150, 110)
    assert bool(candidate.vectors) == (delta == 0)
    assert (candidate.landmarks is None) == bool(delta)


def test_smaller_global_scales_both_axes_and_aligns_on_original():
    """The rounded detector height is 56. Its inverse differs from x."""
    request = replace(REQUEST, width=240, height=113, rgb=bytes(240*113*3))
    detector = Detector([[5, 0, 45, 56, 15, 14, 35, 14, 25, 28, 17, 42, 33, 42, .5]])
    encoder = Encoder([1, 0], [1, 0])
    result = session(detector, encoder, long_edge=120).analyze(request)
    face, = result.observations.values()
    assert detector.calls[0][0] == (120, 56)
    assert face.box == (10, 0, 100, 113)
    assert face.landmarks[0] == pytest.approx((30.5, 28.7589285714))
    assert encoder.aligned[0][0] == (113, 240, 3)


def test_resize_preserves_native_marker_centers():
    """Colour two 2x2 footprints and find them after actual area reduction."""
    rgb = np.zeros((224, 240, 3), np.uint8)
    rgb[28:30, 30:32, 0] = 255
    rgb[36:38, 70:72, 2] = 255

    class Markers(Detector):
        def detect(self, image):
            assert image.shape == (112, 120, 3)
            eyes = []
            for channel in (2, 0):
                (y, x), = np.argwhere(image[:, :, channel] == 255)
                eyes.extend((x, y))
            return 1, np.array([[5, 0, 45, 56, *eyes, 25, 28, 17, 42, 33, 42, .5]], np.float32)

    encoder = Encoder([1, 0], [1, 0])
    request = replace(REQUEST, width=240, height=224, rgb=rgb.tobytes())
    result = session(Markers(), encoder, long_edge=120).analyze(request)
    face, = result.observations.values()
    assert face.landmarks[:2] == ((30.5, 28.5), (70.5, 36.5))
    assert encoder.aligned[0][1][4:8] == [30.5, 28.5, 70.5, 36.5]


def test_detector_failure_cannot_be_a_negative():
    """A zero return is not the successful (1, None) empty result."""
    class Failed(Detector):
        def detect(self, image):
            return 0, None

    assert session(Failed(), Encoder()).analyze(REQUEST).status == "failed"
    result = session(Detector([]), Encoder()).analyze(REQUEST)
    assert result.status == "ok" and not result.observations


def test_cancel_after_original_then_restart():
    """No flipped inference or partial result after cancellation."""
    from concurrent.futures import CancelledError

    encoder = Encoder([3, 0])

    def check():
        if encoder.edges:
            raise CancelledError

    interrupted = session(Detector([FACE]), encoder, check=check).analyze(REQUEST)
    assert interrupted.status == "cancelled" and not hasattr(interrupted, "observations")
    assert len(encoder.edges) == 1
    clean = session(Detector([FACE], [FACE]), Encoder(*([[3, 0], [0, 4]] * 2)))
    retry = clean.analyze(REQUEST)
    assert retry.status == "ok"
    assert clean.analyze(replace(REQUEST, token="new")) == replace(retry, token="new")



def reembed_request():
    """Stored geometry from the same verified pixels under the old encoder."""
    fields = dict(detector="fixture", preprocessing="fixture-bgr", revision="upright-five-v1",
                  width=120, height=112)
    first = analysis.Geometry(**fields, box=(10, 5, 100, 105),
                              landmarks=((30, 40), (70, 40), (50, 60), (35, 80), (65, 80)))
    second = replace(first, box=(20, 5, 110, 105),
                     landmarks=((40, 40), (80, 40), (60, 60), (45, 80), (75, 80)))
    return analysis.ReembedRequest(
        token="again", profile=REQUEST.profile, photo="B", width=120, height=112,
        rgb=REQUEST.rgb, geometry={"second": second, "first": first}, spaces=("xy",),
    )


def _check_missing_solver(name):
    """Run before the first reference import in an isolated interpreter."""
    assert name not in sys.modules
    sys.modules[name] = None
    request = panorama(2304)
    seam = ([], [shifted(1050)], [shifted(26)])
    for tiles in (False, True):
        detector = Detector([], [], [shifted(26)], *seam, *seam) if tiles else Detector([FACE])
        settings = dict(tiles=True, minimum_iou=.7, point_tolerance=.08) if tiles else {}
        consumer = session(detector, Encoder(*([[1, 0]] * 12)), **settings)
        assert consumer.describe().operations == ("analyze", "reembed")
        assert set(consumer.reembed(reembed_request()).vectors) == {"first", "second"}
        face, = consumer.analyze(request).observations.values()
        if tiles:
            assert face.box == (1050, 10, 1150, 110)
            failed = consumer.analyze(request)
            assert failed.status == "unavailable" and not hasattr(failed, "observations")
            assert set(consumer.reembed(reembed_request()).vectors) == {"first", "second"}
            del sys.modules[name]
            merged, = consumer.analyze(request).observations.values()
            assert merged.box == face.box
            assert len(detector.calls) == 9


@pytest.mark.parametrize("dependency", ["networkx", "scipy"])
def test_missing_tile_solver(dependency):
    """Only cross-pass assignment needs the solvers. A repaired session can retry."""
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-c",
         "import runpy, sys; runpy.run_path(sys.argv[1])['_check_missing_solver'](sys.argv[2])",
         __file__, dependency], capture_output=True, text=True, timeout=30,
    )
    assert child.returncode == 0, child.stderr


def test_operation_request_types_are_distinct():
    """Neither operation accepts the other operation's request type."""
    assert not issubclass(analysis.ReembedRequest, AnalyzeRequest)
    assert not issubclass(AnalyzeRequest, analysis.ReembedRequest)


def test_fresh_analysis_requires_an_explicit_analyze_request():
    """Incompatible geometry cannot trigger detection through a mismatched call."""
    detector = Detector([FACE])
    encoder = Encoder([1, 0], [1, 0])
    active = session(detector, encoder)
    stored = reembed_request()
    incompatible = replace(stored, geometry={"first": replace(stored.geometry["first"], landmarks=None)})
    assert active.reembed(incompatible).missing == {"first": {"xy": "incompatible-geometry"}}

    for operation, request in (("analyze", incompatible), ("reembed", REQUEST)):
        failure = getattr(active, operation)(request)
        assert (failure.operation, failure.status, failure.stage) == (operation, "invalid-input", "binding")
        assert (failure.token, failure.profile, failure.photo) == (request.token, request.profile, request.photo)
    assert not detector.calls and not encoder.aligned
    assert len(active.analyze(REQUEST).observations) == 1
    assert len(detector.calls) == 1


def test_mismatched_requests_only_echo_known_string_bindings():
    """Unknown objects must never get callbacks during binding checks."""
    attempts = []

    class Unknown:
        def __getattribute__(self, name):
            attempts.append(name)
            raise AssertionError

    active = open_session()
    for call in (active.analyze, active.reembed):
        failure = call(Unknown())
        assert failure.status == "invalid-input"
        assert (failure.token, failure.profile, failure.photo) == ("", "", "")
    assert not attempts
    failure = active.analyze(replace(reembed_request(), photo=REQUEST.rgb))
    assert (failure.token, failure.profile, failure.photo) == ("again", REQUEST.profile, "")


def test_reembed_unconfigured():
    """The operation exists even when no provider is active."""
    assert hasattr(open_session(), "reembed")
    result = open_session().reembed(reembed_request())
    assert result.status == "unavailable" and result.operation == "reembed"


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
@pytest.mark.parametrize("point,eligible", [
    ((120, 40), False), ((119.5, 40), False), ((119, 40), True),
    ((70, 112), False), ((70, 111.5), False), ((70, 111), True),
    ((70, 4.5), True), ((70, 4.25), False),
])
def test_alignment_checks_centres_against_edges(operation, point, eligible):
    """The centre offset applies at both edges of an upright box."""
    row = FACE.copy()
    row[2:4] = [110, 107]
    row[6:8] = point
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(Detector([row]), encoder)
    if operation == "analyze":
        face, = active.analyze(REQUEST).observations.values()
        assert face.box == (10, 5, 120, 112)
        assert bool(face.vectors) == eligible
        assert (face.landmarks is not None) == eligible
    else:
        request = reembed_request()
        first = request.geometry["first"]
        request.geometry["first"] = replace(
            first, box=(10, 5, 120, 112), landmarks=(first.landmarks[0], point, *first.landmarks[2:]),
        )
        result = active.reembed(request)
        assert "second" in result.vectors
        assert result.missing == ({} if eligible else {"first": {"xy": "incompatible-geometry"}})
    assert len(encoder.aligned) == int(eligible) + int(operation == "reembed")


def test_native_rounding_cannot_move_a_point_to_the_excluded_edge():
    """A stored point inside the original box can round onto its right edge."""
    request = reembed_request()
    first = request.geometry["first"]
    request.geometry["first"] = replace(
        first, landmarks=(first.landmarks[0], (99.499999, 40), *first.landmarks[2:]),
    )
    encoder = Encoder(*([[1, 0]] * 4))
    result = session(Detector(), encoder).reembed(request)
    assert result.missing == {"first": {"xy": "incompatible-geometry"}}
    assert len(encoder.aligned) == 1


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("lower", [True, False])
def test_stored_binary64_centres_before_native_rounding(axis, lower):
    """All three submitted coordinates become 32 in the crop row."""
    request = reembed_request()
    first = request.geometry["first"]
    box = [0., 0., 100., 100.]
    box[axis if lower else axis+2] = 32.5
    points = [(32., 32.), (40., 40.), (50., 60.), (35., 80.), (65., 80.)]
    if not lower:
        points = [(x/4, y/4) for x, y in points]
        points[1] = (32., 32.)
    geometry = {}
    for key, coordinate in zip(("below", "at", "above"),
                               (math.nextafter(32., 0.), 32., math.nextafter(32., math.inf))):
        eye = [32., 32.]
        eye[axis] = coordinate
        points[0 if lower else 1] = tuple(eye)
        geometry[key] = replace(first, box=tuple(box), landmarks=tuple(points))
    encoder = Encoder(*([[1, 0]] * 6))
    result = session(Detector(), encoder).reembed(replace(request, geometry=geometry))
    assert result.status == "ok", result
    eligible = {"at", "above"} if lower else set()  # Even 'below' rounds to the excluded edge.
    assert set(result.vectors) == eligible
    assert result.missing == {k: {"xy": "incompatible-geometry"} for k in geometry.keys()-eligible}
    assert len(encoder.aligned) == len(eligible)


def test_stored_collinearity_before_native_rounding():
    """Every submitted point lies on y = 3x, although FP32 breaks the line."""
    request = reembed_request()
    points = tuple((x, 3*x) for x in (2.**-53, 1., 1.+2.**-23, 2., 3.))
    geometry = replace(request.geometry["first"], box=(0, 0, 10, 10), landmarks=points)
    encoder = Encoder([1, 0], [1, 0])
    result = session(Detector(), encoder).reembed(replace(request, geometry={"line": geometry}))
    assert result.missing == {"line": {"xy": "incompatible-geometry"}}
    assert not encoder.aligned


@pytest.mark.parametrize("code,status,reason", [
    (cv2.Error.StsNoMem, "resource-limit", "load-memory"),
    (cv2.Error.StsError, "failed", "load-failed"),
])
def test_verified_reference_load_failure_disables_both_operations(code, status, reason):
    """A verified loader can exhaust native memory before either operation runs."""
    profile = session(Detector(), Encoder()).describe()

    def fail(assets):
        assert assets == ASSETS
        error = cv2.error("private diagnostic")
        error.code = code
        raise error

    active = _Session(profile, assets=ASSETS, load=fail)
    assert active.describe().operations == ()
    for result in (active.analyze(REQUEST), active.reembed(reembed_request())):
        assert (result.stage, result.status, result.reason) == ("load", status, reason)
        assert "private" not in repr(result)


@pytest.mark.parametrize("stage", ["load", "analysis"])
@pytest.mark.parametrize("code,status,suffix", [
    *((code, "resource-limit", "memory") for code in (8, 14, 635, 1451, 1452, 1453, 1454, 1455, None)),
    (4, "resource-limit", "parent-resource"),
    (1816, "resource-limit", "parent-resource"),
    (1450, "resource-limit", "parent-resource"),
    (5, "failed", "failed"),
    (1117, "failed", "failed"),
    (2, "unavailable", None),
    (126, "unavailable", None),
    (127, "unavailable", None),
    (182, "unavailable", None),
    (1157, "unavailable", None),
])
def test_parent_os_failure(stage, code, status, suffix):
    """Both operations share verified setup, bounded failures and pixel lifetime."""
    from gpu_accelerated_face_detection._reference import Reference

    def refuse():
        if code is None:
            raise OSError(errno.ENOMEM, "private path")
        error = OSError(0, "private path", None, code)
        # A conflicting translation must never override the original Windows error.
        error.errno = errno.EINVAL if suffix == "memory" else errno.ENOMEM
        if stage == "analysis" and code in (5, 14):
            error.errno = errno.EMFILE
        raise error

    class Interrupted(Encoder):
        def feature(self, crop):
            refuse()

    profile = session(Detector(), Encoder()).describe()
    encoder = Interrupted()
    loads = []

    def load(assets):
        loads.append(dict(assets))
        if stage == "load":
            refuse()
        return Reference(profile, Detector([FACE]), encoder, lambda: None)

    active = _Session(profile, assets=ASSETS, load=load)
    assert active.describe().operations == (() if stage == "load" else profile.operations)
    actual, expected = [], []
    for operation, request in (("analyze", REQUEST), ("reembed", reembed_request())):
        pixels = bytearray(request.rgb)
        with memoryview(pixels) as rgb:
            result = getattr(active, operation)(replace(request, rgb=rgb))
        pixels.clear()
        actual.append(result)
        expected.append(analysis.AnalysisFailure(
            operation=operation, token=request.token, profile=request.profile, photo=request.photo,
            stage=stage, status=status, reason=f"{stage}-{suffix}" if suffix else "dependency-unavailable",
        ))
    assert loads == [ASSETS]
    assert len(encoder.aligned) == (0 if stage == "load" else 2)
    assert actual == expected

    retry = session(Detector([FACE]), Encoder(*([[1, 0]] * 6)))
    assert len(retry.analyze(REQUEST).observations) == 1
    assert set(retry.reembed(reembed_request()).vectors) == {"first", "second"}


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
@pytest.mark.parametrize("opposite", [True, False])
def test_normalized_sum_rejects_residue_but_allows_tiny_features(operation, opposite):
    pair = [[1, 1], [-3, -3]] if opposite else [[1e-40, 0], [1e-40, 0]]
    active = session(Detector([FACE]), Encoder(*(pair * 2)))
    if operation == "analyze":
        face, = active.analyze(REQUEST).observations.values()
        vectors, missing = face.vectors, face.missing
    else:
        result = active.reembed(reembed_request())
        vectors, missing = result.vectors.get("first", {}), result.missing.get("first", {})
    if opposite:
        assert not vectors and missing == {"xy": "invalid-vector"}
    else:
        assert not missing and vectors == {"xy": struct.pack("<ff", 1, 0)}


def assert_flip_pair(a, b, expected):
    """Check both view orders and both consumers, including the small components."""
    for pair in ((a, b), (b, a)):
        active = session(Detector([FACE]), Encoder(*(pair * 2)), dimension=len(a))
        request = reembed_request()
        with np.errstate(all="raise"):
            result = active.analyze(REQUEST)
            assert result.status == "ok", result
            face, = result.observations.values()
            retry = active.reembed(replace(request, geometry={"first": request.geometry["first"]}))
            assert retry.status == "ok", retry
        assert retry.vectors.get("first", {}) == face.vectors
        assert retry.missing.get("first", {}) == face.missing
        if expected is None:
            assert not face.vectors and face.missing == {"xy": "invalid-vector"}
        else:
            assert not face.missing
            assert face.vectors == {"xy": struct.pack(f"<{len(a)}f", *expected)}


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("k,units", [(6, 1), (7, 1), (8, 0)])
def test_flip_subnormal_midpoint(scale, sign, k, units):
    """The third component at k=7 is just above half a subnormal step."""
    # With t=2**-29, its magnitude in subnormal units is
    # 6/(5+k) * (1 + (k-5)*(3*k+5)*t²/8 + O(t⁴)).
    a = (2**60, 5*2**31, sign*3*2**-117)
    b = (-scale, k*scale*2**-29, 0)
    assert_flip_pair(a, b, ((k-5)*2**-30, 1, sign*float(units)*2**-149))


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("k,steps", [(4, 2), (7, 3), (8, 4)])
def test_flip_normal_midpoint(scale, sign, k, steps):
    """The fifth magnitude at k=7 rounds down to little-endian 03008032."""
    # The leading 2**-26 + k*2**-50 loses a positive correction of order
    # 2**-78 from normalization, decisive at the midpoint for odd k.
    a = (1, 1, 0, 0, sign*2**-25)
    b = (0, 0, scale, scale, sign*k*scale*2**-49)
    assert_flip_pair(a, b, (.5, .5, .5, .5, sign*(2**-26 + steps*2**-49)))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("last,rounded", [
    (1, (1, 16, 4, 2, 1)), (2, (0, 16, 4, 2, 1)), (3, (0, 15, 3, 1, 1)),
])
def test_flip_exact_midpoints(sign, last, rounded):
    """Check both tie parities and perturb the norm below binary64 resolution."""
    # Each block contributes 1023 * 1024**j squared units. With last=2,
    # adding the initial one makes the norm exactly 2**150 units, or 2.
    tail = [n << (5*j) for j in range(1, 30) for n in (31, 7, 3, 2)] + [0]*7
    unit = sign*2**-149
    view = [n*unit for n in [1, 31, 7, 3, last] + tail]
    expected = [n*unit for n in rounded] + [n*unit/2 for n in tail]
    assert_flip_pair(view, view, expected)


def test_flip_accepts_minimum_subnormal_view():
    """A tiny but nonzero row has the same weight as a large row."""
    assert_flip_pair((2**-149, 0, 0), (0, 2.**127, 0), (math.sqrt(.5), math.sqrt(.5), 0))


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("k", [-4, -3, -2, 2, 3, 4])
def test_flip_preserves_small_components(scale, k):
    """Straddle the former binary64 shortcut at sum length 2**-26."""
    d = k * 2**-27
    # The leading terms |d|/4 and sign(d) are exact to FP32 here.
    expected = (abs(d)/4, abs(d)/4, math.copysign(1., d))
    assert_flip_pair((1, 1, 0), (-scale, -scale, scale*d), expected)


@pytest.mark.parametrize("sign", [-1, 1])
def test_flip_cancellation_in_one_coordinate(sign):
    """A sum of length about sqrt(2) can still have a subnormal component."""
    scale, d = 2.**127, 2**-73
    # Only the first terms oppose. Normalizing leaves sign*d²/8, 1, d/2
    # to FP32 precision, including the smallest nonzero FP32 magnitude.
    assert_flip_pair((sign, 1, 0), (-sign*scale, scale, scale*d), (sign*2**-149, 1, d/2))
    assert_flip_pair((sign, 1, -0.), (-3*sign, 3, -0.), (0, 1, -0.))


@pytest.mark.parametrize("scale", [1, 3])
@pytest.mark.parametrize("k", [-46, -45, -44, 44, 45, 46])
def test_flip_near_cancellation_is_scale_invariant(scale, k):
    """The sum has length about |d|/sqrt(2), straddling 2**-50 at 45/46."""
    d = k * 2**-55
    # Rationalizing sqrt(1+d²/2)-1 gives d²/4 to leading order.
    # After normalization the omitted relative terms are O(d²), below FP32 precision.
    expected = None if abs(k) <= 45 else (abs(d)/4, abs(d)/4, math.copysign(1., d))
    assert_flip_pair((1, 1, 0), (-scale, -scale, scale*d), expected)


@pytest.mark.parametrize("scale", [2**-49, 1., 2.**127])
@pytest.mark.parametrize("extra", [False, True])
def test_flip_distinguishes_sums_rounding_to_the_cutoff(scale, extra):
    """The squared length is t² + z² - 3t⁴/4 + O(t⁶), even for subnormal scale*z."""
    t = 2**-50
    z = t*t if extra else 0.
    expected = (t/2, 1., t) if extra else None
    assert_flip_pair((1, 0, 0), (-scale, scale*t, scale*z), expected)
    # Rotate the axes and reverse two signs.
    rotated = (-t, -t/2, 1.) if extra else None
    assert_flip_pair((0, -1, 0), (-scale*z, scale, scale*t), rotated)


def test_flip_survives_recycled_crop_and_feature_storage():
    class Recycling(Encoder):
        scratch = np.zeros((1, 2), np.float32)

        def feature(self, crop):
            self.scratch[:] = super().feature(crop)
            crop.fill(0)
            return self.scratch

    encoder = Recycling([1, 0], [0, 1])
    face, = session(Detector([FACE]), encoder).analyze(REQUEST).observations.values()
    assert encoder.edges[1] == ([0, 0, 0], [0, 0, 255])
    assert struct.unpack("<2f", face.vectors["xy"]) == pytest.approx((.70710678, .70710678))


@pytest.mark.parametrize("operation,method", [
    ("analyze", "resize"), ("analyze", "setInputSize"), ("analyze", "detect"),
    ("analyze", "cvtColor"), ("analyze", "feature"), ("reembed", "cvtColor"),
    ("reembed", "alignCrop"), ("analyze", "Laplacian"), ("reembed", "flip"),
    ("reembed", "feature"),
])
@pytest.mark.parametrize("code,status", [(cv2.Error.StsNoMem, "resource-limit"), (cv2.Error.StsError, "failed")])
def test_native_errors_are_bounded(monkeypatch, operation, method, code, status):
    detector, encoder = Detector([FACE]), Encoder(*([[1, 0]] * 4))
    active = session(detector, encoder, long_edge=119 if method == "resize" else 120)
    calls = []

    def fail(*args, **kwargs):
        calls.append(method)
        error = cv2.error("private diagnostic")
        error.code = code
        raise error

    owner = next(obj for obj in (detector, encoder, cv2) if hasattr(obj, method))
    monkeypatch.setattr(owner, method, fail)
    result = active.analyze(REQUEST) if operation == "analyze" else active.reembed(reembed_request())
    assert calls == [method]
    assert result.status == status and result.stage == "analysis"
    assert "private" not in repr(result)


def test_reembed_needs_no_quality_measurements(monkeypatch):
    """A failed sharpness provider must not prevent compatible embeddings."""
    def unavailable(*args):
        raise MemoryError

    monkeypatch.setattr(cv2, "Laplacian", unavailable)
    encoder = Encoder(*([[1, 0]] * 4))
    result = session(Detector(), encoder).reembed(reembed_request())
    assert result.status == "ok"
    assert result.vectors == {key: {"xy": struct.pack("<ff", 1, 0)} for key in ("first", "second")}
    assert len(encoder.edges) == 4


def test_reembed_cancellation_after_first_feature():
    """Abort both the mirror and later geometry without publishing a prefix."""
    from concurrent.futures import CancelledError

    encoder = Encoder([1, 0])

    def check():
        if encoder.edges:
            raise CancelledError

    result = session(Detector(), encoder, check=check).reembed(reembed_request())
    assert result.status == "cancelled" and not hasattr(result, "vectors")
    assert len(encoder.edges) == len(encoder.aligned) == 1


@pytest.mark.parametrize("eligible", [None, 0, 2])
def test_reembed_converts_once_only_if_needed(monkeypatch, eligible):
    request = reembed_request()
    geometry = {} if eligible is None else dict(request.geometry)
    if eligible is not None:
        geometry = {"stale": replace(geometry["first"], detector="old"), **(geometry if eligible else {})}
    conversions = []
    convert = cv2.cvtColor

    def count(image, code):
        assert code != cv2.COLOR_BGR2GRAY
        if code == cv2.COLOR_RGB2BGR:
            conversions.append(image.shape)
            if not eligible:
                raise MemoryError
        return convert(image, code)

    monkeypatch.setattr(cv2, "cvtColor", count)
    encoder = Encoder(*([[1, 0]] * 4))
    result = session(Detector(), encoder).reembed(replace(request, geometry=geometry))
    assert result.status == "ok"
    assert result.missing == ({} if eligible is None else {"stale": {"xy": "incompatible-geometry"}})
    assert len(result.vectors) == len(encoder.aligned) == (eligible or 0)
    assert len(conversions) == int(bool(eligible))


def test_reembed_binds_by_id_and_never_redetects():
    """Depend on landmark location rather than an encoder call counter."""
    class PositionEncoder(Encoder):
        def feature(self, crop):
            return np.array([[1, 0] if self.aligned[-1][1][4] == 30 else [0, 1]], np.float32)

    request = reembed_request()
    encoder = PositionEncoder()
    active = session(Detector(), encoder)
    for geometry in (request.geometry, dict(reversed(request.geometry.items()))):
        result = active.reembed(replace(request, geometry=geometry))
        assert result.status == "ok" and result.operation == "reembed"
        assert (result.token, result.profile, result.photo) == ("again", REQUEST.profile, "B")
        assert result.vectors == {"first": {"xy": struct.pack("<ff", 1, 0)},
                                  "second": {"xy": struct.pack("<ff", 0, 1)}}
        with pytest.raises(TypeError):
            result.vectors["first"]["xy"] = b""
    assert len(encoder.aligned) == 4


@pytest.mark.parametrize("change", [
    {"detector": "old"}, {"revision": "new"}, {"width": 121},
    {"preprocessing": "rotated"}, {"landmarks": None}, {"box": (100, 5, 110, 105)},
])
def test_incompatible_geometry_requires_analysis(change):
    """Keep good IDs, but never embed a crop using stale geometry."""
    request = reembed_request()
    request.geometry["first"] = replace(request.geometry["first"], **change)
    encoder = Encoder([1, 0], [1, 0])
    result = session(Detector(), encoder).reembed(request)
    assert result.status == "ok"
    assert result.missing["first"] == {"xy": "incompatible-geometry"}
    assert result.vectors["second"] == {"xy": struct.pack("<ff", 1, 0)}
    assert len(encoder.aligned) == 1


@pytest.mark.parametrize("changes", [
    {"spaces": ()}, {"spaces": ("other",)}, {"spaces": ("xy", "xy")},
    {"geometry": {"unknown": "wrong"}}, {"profile": "other"}, {"rgb": b"short"},
])
def test_reembed_rejects_bad_requests_before_inference(changes):
    """A malformed request has no successful prefix."""
    encoder = Encoder()
    result = session(Detector(), encoder).reembed(replace(reembed_request(), **changes))
    assert result.operation == "reembed" and result.status == "invalid-input"
    assert not encoder.aligned and not hasattr(result, "vectors")


def test_unusable_crop_preserves_detection_without_inference():
    """An empty alignment cannot erase a valid box."""
    class Empty(Encoder):
        def alignCrop(self, image, face):
            return None

    encoder = Empty()
    result = session(Detector([FACE]), encoder).analyze(REQUEST)
    assert result.status == "ok" and not encoder.edges
    face, = result.observations.values()
    assert face.missing == {"xy": "unaligned"} and face.box == (10, 5, 100, 105)
    stored = session(Detector(), encoder).reembed(reembed_request())
    assert stored.missing == {key: {"xy": "unaligned"} for key in ("first", "second")}
    assert not stored.vectors and not encoder.edges


def test_failed_original_never_needs_flip():
    """Do not spend a second inference on an already failed branch."""
    encoder = Encoder([0, 0])
    result = session(Detector([FACE]), encoder).analyze(REQUEST)
    assert result.status == "ok" and len(encoder.edges) == 1
    face, = result.observations.values()
    assert face.missing == {"xy": "invalid-vector"}


@pytest.mark.parametrize("error, status", [
    (FileNotFoundError("private"), "failed"), (ImportError("private"), "failed"),
    (OSError(0, "private", None, 126), "failed"),
    (OSError(0, "private", None, 1816), "resource-limit"),
    (KeyError("private"), "invalid-input"), (CancelledError("private"), "cancelled"),
])
def test_stored_reader_failure(error, status):
    class Records(dict):
        def __getitem__(self, key):
            raise error

    request = reembed_request()
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(Detector(), encoder)
    result = active.reembed(replace(request, geometry=Records(request.geometry)))
    assert (result.stage, result.status) == ("binding", status)
    assert "private" not in repr(result) and not encoder.aligned
    assert active.reembed(request).status == "ok"


@pytest.mark.parametrize("declared", [1, 2, 3])
def test_stored_cardinality_before_inference(declared):
    class Records(dict):
        def __len__(self):
            return declared

    request = reembed_request()
    encoder = Encoder(*([[1, 0]] * 4))
    result = session(Detector(), encoder).reembed(replace(request, geometry=Records(request.geometry)))
    if declared == 2:
        assert result.status == "ok" and result.vectors.keys() == request.geometry.keys()
    else:
        assert result.status == "invalid-input" and result.reason == "stored-geometry-or-space"
        assert not encoder.aligned


@pytest.mark.parametrize("error, status", [
    (ValueError, "failed"), (KeyError, "failed"), (TypeError, "failed"),
    (OverflowError, "failed"), (MemoryError, "resource-limit"),
    (FileNotFoundError, "failed"), (ImportError, "failed"),
])
def test_stored_probe_failure(error, status):
    def check():
        raise error("private")

    encoder = Encoder()
    result = session(Detector(), encoder, check).reembed(reembed_request())
    assert result.status == status and "private" not in repr(result)
    assert not encoder.aligned


@pytest.mark.parametrize("error", [FileNotFoundError, ImportError])
def test_analysis_probe_failure_before_detection(error):
    def check():
        raise error("private")

    detector = Detector([FACE])
    result = session(detector, Encoder(), check).analyze(REQUEST)
    assert (result.status, result.reason) == ("failed", "analysis-failed")
    assert not detector.calls and "private" not in repr(result)


@pytest.mark.parametrize("phase", ["row", "pair"])
def test_result_probe_failure(monkeypatch, phase):
    from gpu_accelerated_face_detection import _reference, _session

    pending = False

    def check():
        if pending:
            raise ValueError("private")

    def batch(self, width, height, pixels):
        nonlocal pending
        pending = phase == "row"
        return (("a", face), ("b", face)), (analysis.Pair(first="a", second="b", kind="unknown"),)

    def pairs(*args):
        nonlocal pending
        pending = True
        return validate(*args)

    face, = session(Detector([FACE]), Encoder([1, 0], [1, 0])).analyze(REQUEST).observations.values()
    validate = _session._validate_pairs
    monkeypatch.setattr(_session, "_validate_pairs", pairs)
    monkeypatch.setattr(_reference.Reference, "__call__", batch)
    result = session(Detector(), Encoder(), check).analyze(REQUEST)
    assert (result.status, result.reason) == ("failed", "result-failed")


@pytest.mark.parametrize("operation", ["analyze", "reembed"])
def test_cancel_before_result_publication(monkeypatch, operation):
    from concurrent.futures import CancelledError
    from gpu_accelerated_face_detection import _session

    pending = False

    def check():
        if pending:
            raise CancelledError

    name = "Analysis" if operation == "analyze" else "Reembedding"
    build = getattr(_session, name)

    def finish(**fields):
        nonlocal pending
        result = build(**fields)
        pending = True
        return result

    monkeypatch.setattr(_session, name, finish)
    active = session(Detector([FACE]), Encoder(*([[1, 0]] * 4)), check)
    result = active.analyze(REQUEST) if operation == "analyze" else active.reembed(reembed_request())
    assert pending and isinstance(result, analysis.AnalysisFailure)
    assert result.status == "cancelled"


@pytest.mark.parametrize("disconnected", [False, True])
def test_reembed_cancelled_before_stored_reader(disconnected):
    """Cancellation precedes every reader callback but follows static validation."""
    reads = []

    class Records(dict):
        def __len__(self):
            reads.append("length")
            if disconnected:
                raise FileNotFoundError("private")
            return super().__len__()

        def __iter__(self):
            reads.append("keys")
            return super().__iter__()

        def __getitem__(self, key):
            reads.append(key)
            return super().__getitem__(key)

    request = reembed_request()
    stored = replace(request, geometry=Records(request.geometry))
    cancelled = True
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(Detector(), encoder, check=lambda: cancelled)
    assert active.reembed(replace(stored, spaces=("unknown",))).status == "invalid-input"
    result = active.reembed(stored)
    assert (result.stage, result.status) == ("binding", "cancelled")
    assert not reads and not encoder.aligned and not hasattr(result, "vectors")

    cancelled = False
    if disconnected:
        result = active.reembed(stored)
        assert (result.status, result.reason) == ("failed", "binding-failed")
        assert reads == ["length"] and not encoder.aligned
    else:
        result = active.reembed(replace(request, geometry=Records({"first": None})))
        assert result.status == "invalid-input" and not encoder.aligned
    assert active.reembed(request).status == "ok"


@pytest.mark.parametrize("stop", ["length", "iterator", "advance", "lookup"])
def test_reembed_stops_before_disconnected_geometry_step(stop):
    reads = []

    def read(step):
        if stop in reads:
            raise FileNotFoundError
        reads.append(step)

    class Records(dict):
        def __len__(self):
            read("length")
            return super().__len__()

        def __iter__(self):
            read("iterator")
            self.keys_iter = super().__iter__()
            return self

        def __next__(self):
            read("advance")
            return next(self.keys_iter)

        def __getitem__(self, key):
            read("lookup")
            return super().__getitem__(key)

    request = reembed_request()
    stored = replace(request, geometry=Records(request.geometry))
    encoder = Encoder(*([[1, 0]] * 4))
    active = session(Detector(), encoder, check=lambda: stop in reads)
    result = active.reembed(stored)
    assert (result.stage, result.status) == ("binding", "cancelled")
    assert reads[-1] == stop and not encoder.aligned
    reads.clear()
    assert active.reembed(request).status == "ok"


def test_reembed_cancellation_during_validation():
    """A cancellation probe must interrupt even a large geometry submission."""
    from concurrent.futures import CancelledError

    class Recording(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    request = reembed_request()
    records = Recording(request.geometry)

    def check():
        if records.reads:
            raise CancelledError

    active = session(Detector(), Encoder(), check=check)
    result = active.reembed(replace(request, geometry=records))
    assert result.status == "cancelled" and records.reads == 1
    assert not hasattr(result, "vectors")


@pytest.mark.parametrize("changes", [
    {"long_edge": True}, {"long_edge": 1601}, {"tiles": True},
    {"weighted": True}, {"tiles": True, "minimum_iou": .5, "point_tolerance": float("nan")},
])
def test_comparison_requires_explicit_consistent_settings(changes):
    """No implicit thresholds, fallback profile or tile comparison."""
    with pytest.raises(ValueError, match="invalid profile"):
        session(Detector(), Encoder(), **changes)


@pytest.mark.parametrize("bad", [
    [float("nan"), *FACE[1:]], [0, 0, -1, *FACE[3:]], [*FACE[:-1], float("inf")],
])
def test_malformed_detector_batch_is_atomic(bad):
    """A later corrupt detector row must invalidate earlier work."""
    result = session(Detector([FACE, bad]), Encoder([1, 0], [1, 0])).analyze(REQUEST)
    assert result.status == "failed" and not hasattr(result, "observations")


@pytest.mark.parametrize("count", [0, 1])
def test_rectangular_wrong_width_is_not_a_negative(count):
    class WrongWidth(Detector):
        def detect(self, image):
            return 1, np.array([FACE[:-1]], np.float32)[:count]

    result = session(WrongWidth(), Encoder()).analyze(REQUEST)
    assert result.status == "failed" and not hasattr(result, "observations")


def test_overlapping_boxes_with_incompatible_landmarks_survive():
    """IoU alone cannot suppress a neighbouring face."""
    other = shifted(26)
    other[4] += 12
    detector = Detector([], [shifted(1050)], [other])
    result = session(detector, Encoder(*([[1, 0]] * 4)), tiles=True,
                     minimum_iou=.7, point_tolerance=.08).analyze(panorama(2304))
    assert sorted(face.landmarks[0][0] for face in result.observations.values()) == [1070, 1082]
