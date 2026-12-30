"""Private serial OpenCV CPU comparison. No asset lookup or model construction."""

import math
from collections.abc import Callable, Iterator
from typing import Protocol

import cv2
import numpy as np

from ._association import Detection, associate, origins
from .analysis import Description, Geometry, MissingReason, Observation, QualityCues


class Detector(Protocol):
    """Loaded YuNet interface. The input belongs to the caller until return."""

    def setInputSize(self, size: tuple[int, int]) -> None: ...
    def detect(self, image: np.ndarray) -> tuple[int, np.ndarray | None]: ...


class Encoder(Protocol):
    """Loaded SFace interface. Outputs may reuse scratch on the next call."""

    def alignCrop(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None: ...
    def feature(self, crop: np.ndarray) -> np.ndarray: ...


def _alignable(box, landmarks) -> bool:
    """Require five distinct, ordered, non-collinear points on this face.

    Check at the precision consumed by alignCrop, including after fusion.
    """
    if landmarks is None:
        return False
    left, top, right, bottom = box
    if not all(left <= x <= right and top <= y <= bottom for x, y in landmarks):
        return False
    points = tuple(map(tuple, np.array(landmarks, np.float32).tolist()))
    (x, y), (a, b), _, mouth1, mouth2 = points
    return (
        len(set(points)) == 5 and x <= a and mouth1[0] <= mouth2[0]
        and any((a-x)*(v-y) != (b-y)*(u-x) for u, v in points[2:])
    )


def _unit(values: np.ndarray) -> np.ndarray | None:
    """Normalize in double precision so even finite FP32 extremes are safe."""
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        return None
    return values / norm


class Reference:
    """Own the two verified model handles for one G1 profile. Never cache pixels.

    Propagate provider and malformed batch errors to the session. A bad
    recognition vector invalidates only that observation's vector.
    """

    def __init__(
        self, profile: Description, detector: Detector, encoder: Encoder,
        check: Callable[[], None],
    ):
        """Require a cancellation probe and verified handles for this exact manifest."""
        if profile.reference is None or not all(callable(method) for method in (
            check, detector.setInputSize, detector.detect, encoder.alignCrop, encoder.feature,
        )):
            raise ValueError
        self.profile = profile
        self.settings = profile.reference
        self.space, = profile.spaces
        self.detector = detector
        self.encoder = encoder
        self.check = check

    def _detect(self, image: np.ndarray) -> Iterator[Detection]:
        """Visit one bounded native tile at a time after the global pass."""
        yield from self._pass(image, 0, 0, 0)
        height, width = image.shape[:2]
        if self.settings.tiles and max(width, height) > 1600:
            source = 0
            for y in origins(height):
                for x in origins(width):
                    source += 1
                    yield from self._pass(image[y:y+1280, x:x+1280], source, x, y)

    def _pass(self, image: np.ndarray, source: int, dx: int, dy: int) -> Iterator[Detection]:
        """Invert actual rounded detector dimensions separately on each axis."""
        height, width = image.shape[:2]
        self.check()
        scale = 1. if source else min(1., self.settings.long_edge / max(width, height))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        if scale < 1:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self.detector.setInputSize(size)
        self.check()
        status, rows = self.detector.detect(image)
        self.check()
        if type(status) is not int or status != 1:
            raise ValueError
        if rows is None:
            return
        if type(rows) is not np.ndarray or rows.ndim != 2 or rows.shape[1] != 15 or rows.dtype != np.float32:
            raise ValueError
        sx, sy = width / size[0], height / size[1]
        for row in rows:
            self.check()
            x, y, w, h, *points, score = row.tolist()
            if not all(map(math.isfinite, (x, y, w, h, score))) or not 0 <= score <= 1:
                raise ValueError
            # A face may straddle a frame edge. Only retain its visible area.
            box = (max(0., x * sx), max(0., y * sy),
                   min(width, (x + w) * sx), min(height, (y + h) * sy))
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError
            landmarks = tuple((a * sx, b * sy) for a, b in zip(points[::2], points[1::2]))
            left, top, right, bottom = box
            mapped = tuple((a+dx, b+dy) for a, b in landmarks) if _alignable(box, landmarks) else None
            yield Detection((left+dx, top+dy, right+dx, bottom+dy), mapped, score, source)

    def _feature(self, crop: np.ndarray) -> np.ndarray | None:
        """Detach one SFace row before another call can overwrite it."""
        self.check()
        raw = self.encoder.feature(crop)
        self.check()
        if type(raw) is not np.ndarray or raw.shape != (1, self.space.dimension) or raw.dtype != np.float32:
            return None
        return _unit(raw[0].astype(np.float64))

    def _observe(self, image: np.ndarray, face: Detection) -> Observation:
        """Align at native resolution and give both views equal unit weight."""
        self.check()
        if not _alignable(face.box, face.landmarks):
            return Observation(
                box=face.box, score=face.score, tier="unusable", vectors={},
                missing={self.space.id: "missing-landmarks"},
            )
        left, top, right, bottom = face.box
        points = [v for point in face.landmarks for v in point]
        # OpenCV 5.1 alignCrop indexes (0, 4+i). A flat array may bind as a column.
        row = np.array([[left, top, right-left, bottom-top, *points, face.score]], np.float32)
        crop = self.encoder.alignCrop(image, row)
        self.check()
        if type(crop) is not np.ndarray or crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
            return Observation(
                box=face.box, landmarks=face.landmarks, score=face.score, tier="unusable",
                vectors={}, missing={self.space.id: "unaligned"},
            )
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        (x, y), (a, b) = face.landmarks[:2]
        cues = QualityCues(
            eye_distance=math.hypot(a-x, b-y), roll_degrees=math.degrees(math.atan2(b-y, a-x)),
            mean_luma=float(gray.mean()), laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        )
        original = self._feature(crop)
        vector = None
        if original is not None:
            flipped = self._feature(cv2.flip(crop, 1))
            if flipped is not None:
                vector = _unit(original + flipped)
        return Observation(
            box=face.box, landmarks=face.landmarks, score=face.score, cues=cues,
            tier="uncertain" if vector is not None else "unusable",
            vectors={} if vector is None else {self.space.id: vector.astype("<f4").tobytes()},
            missing={self.space.id: "invalid-vector"} if vector is None else {},
        )

    def frame(self, width: int, height: int, pixels: memoryview) -> np.ndarray:
        """Convert once for the current call. The session owns this BGR image."""
        self.check()
        rgb = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def reembed(self, image: np.ndarray, geometry: Geometry) -> bytes | MissingReason:
        """Reuse only corresponding geometry, without running the detector."""
        self.check()
        if (
            geometry.detector != self.profile.detector
            or geometry.preprocessing != self.profile.preprocessing
            or geometry.revision != self.settings.geometry
            or (geometry.height, geometry.width) != image.shape[:2]
            or not _alignable(geometry.box, geometry.landmarks)
        ):
            return "incompatible-geometry"
        # alignCrop reads only landmarks. The score slot is unused for stored geometry.
        face = self._observe(image, Detection(geometry.box, geometry.landmarks, 0., 0))
        if face.missing:
            return face.missing[self.space.id]
        return face.vectors[self.space.id]

    def __call__(self, width: int, height: int, pixels: memoryview):
        """Consume the validated borrowed RGB buffer and return local rows."""
        image = self.frame(width, height, pixels)
        faces = associate(self._detect(image), self.settings, self.check)
        rows = tuple((str(i), self._observe(image, face)) for i, face in enumerate(faces))
        self.check()
        return rows, ()
