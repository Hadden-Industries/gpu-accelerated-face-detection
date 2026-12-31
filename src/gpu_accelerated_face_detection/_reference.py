"""Private serial OpenCV CPU comparison. No asset lookup or model construction."""

import math
from collections.abc import Callable, Iterator
from fractions import Fraction
from typing import Protocol

import cv2
import numpy as np

from ._detection import Detection, associate, origins
from ._session import _invoke, _poll
from .analysis import Description, Geometry, MissingReason, Observation, QualityCues


class Detector(Protocol):
    """Loaded YuNet interface. The input belongs to the caller until return."""

    def setInputSize(self, size: tuple[int, int]) -> None: ...
    def detect(self, image: np.ndarray) -> tuple[int, np.ndarray | None]: ...


class Encoder(Protocol):
    """Loaded SFace interface. Outputs may reuse scratch on the next call."""

    def alignCrop(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None: ...
    def feature(self, crop: np.ndarray) -> np.ndarray: ...


def _rounding_intervals(measurements, sx, sy, dx, dy):
    """Map the four independent YuNet rounding cells to upright pixel units."""
    # Powers of two have unequal neighbour distances. At the finite limits
    # the overflow midpoint is half an inward step beyond the last value.
    with np.errstate(over="ignore", under="ignore"):
        lower = np.nextafter(measurements, -np.inf).tolist()
        upper = np.nextafter(measurements, np.inf).tolist()
    intervals = []
    for value, below, above, scale, offset in zip(
        measurements.tolist(), lower, upper, (sx, sy, sx, sy), (dx, dy, 0, 0),
    ):
        if not math.isfinite(below):
            below = value - (above-value)
        if not math.isfinite(above):
            above = value + (value-below)
        # Adjacent FP32 midpoints fit exactly in binary64, even at zero.
        intervals.append((offset + Fraction((below+value)/2)*scale,
                          offset + Fraction((above+value)/2)*scale))
    return tuple(intervals)


def _valid_points(box, landmarks) -> bool:
    """Test half-open containment and non-collinearity without rounding any arithmetic."""
    if landmarks is None:
        return False
    left, top, right, bottom = map(Fraction, box)
    landmarks = tuple((Fraction(u), Fraction(v)) for u, v in landmarks)

    (x, y), (a, b), _, mouth1, mouth2 = landmarks
    return (
        all(u >= 0 and v >= 0 and 2*left <= 2*u+1 < 2*right and 2*top <= 2*v+1 < 2*bottom
            for u, v in landmarks)
        and len(set(landmarks)) == 5 and x <= a and mouth1[0] <= mouth2[0]
        and any((a-x)*(v-y) != (b-y)*(u-x) for u, v in landmarks[2:])
    )


def _native_points(landmarks):
    """Return the exact binary coordinates read by alignCrop from the row."""
    return tuple(map(tuple, np.array(landmarks, np.float32).tolist()))


def _crop_coordinate(value):
    """Keep the closest binary64 coordinate that rounds directly to the intended FP32."""
    rounded = float(value)
    if not isinstance(value, Fraction) or value == rounded:
        return rounded
    # Every FP32 midpoint is exact in binary64. Only landing on one from
    # the side opposite its even endpoint can cause a second rounding error.
    toward = math.inf if value > rounded else -math.inf
    step = math.nextafter(rounded, toward)
    native, adjacent = float(np.float32(rounded)), float(np.float32(step))
    if native != adjacent and rounded == (native+adjacent)/2:
        return step
    return rounded


def _validated_crop_points(box, landmarks):
    """Return publication and native coordinates after exact and FP32 checks."""
    if not _valid_points(box, landmarks):
        return None
    points = tuple((_crop_coordinate(x), _crop_coordinate(y)) for x, y in landmarks)
    native = _native_points(points)
    return (points, native) if _valid_points(box, native) else None


def _publish_axis(low, high, values, native):
    """Round one proven-valid axis jointly, preserving every native coordinate."""
    half = Fraction(1, 2)
    # Only move a rounded edge if it would exclude a native centre. One
    # outward step brackets the exact edge and cannot cross an integer frame limit.
    if Fraction(min(native)) + half < low:
        low = math.nextafter(low, -math.inf)
    if Fraction(max(native)) + half >= high:
        high = math.nextafter(high, math.inf)

    # Compute the first and last representable pixel coordinates inside
    # the published edges. Clamping toward an eligible native point stays
    # in its FP32 rounding cell, even when binary64 spacing changes at an edge.
    start, stop = Fraction(low) - half, Fraction(high) - half
    first, last = float(start), float(stop)
    if first < start:
        first = math.nextafter(first, math.inf)
    if last >= stop:
        last = math.nextafter(last, -math.inf)
    return low, high, tuple(min(last, max(first, value)) for value in values)


def _publish_geometry(box, landmarks):
    """Keep every visible box positive and preserve crop eligibility at both precisions."""
    edges = tuple(map(float, box))
    validated = _validated_crop_points(box, landmarks)
    if validated is None:
        # Without native centres to constrain rounding, a visible interval
        # can collapse to one float. Move only inward-rounded edges of that
        # interval. One step encloses the exact edge within the integer frame.
        rounded = list(edges)
        for low, high in ((0, 2), (1, 3)):
            if edges[low] == edges[high] and box[low] < box[high]:
                if edges[low] > box[low]:
                    rounded[low] = math.nextafter(edges[low], -math.inf)
                if edges[high] < box[high]:
                    rounded[high] = math.nextafter(edges[high], math.inf)
        return tuple(rounded), None
    points, native = validated
    if _valid_points(edges, points) and _valid_points(edges, native):
        return edges, points

    xs, ys = zip(*points)
    nx, ny = zip(*native)
    left, right, xs = _publish_axis(edges[0], edges[2], xs, nx)
    top, bottom, ys = _publish_axis(edges[1], edges[3], ys, ny)
    edges = left, top, right, bottom
    points = tuple(zip(xs, ys))
    # Binary64 rounding can also make a non-collinear set collinear.
    # In that case the already verified crop itself supplies a valid representation.
    if not _valid_points(edges, native):
        return edges, None
    if not _valid_points(edges, points) or _native_points(points) != native:
        points = native
    return edges, points


def _opencv(callback, args, kwargs):
    """Translate OpenCV allocation status at the optional provider boundary."""
    try:
        return callback(*args, **kwargs)
    except cv2.error as error:
        if error.code == cv2.Error.StsNoMem:
            raise MemoryError from None
        raise


def _native(callback, *args, **kwargs):
    """Consume native failures before any enclosing generator unwinds."""
    return _invoke(_opencv, callback, args, kwargs)


_MIN_SUM_NORM = 4 * math.ulp(1.)
_COSINE_SQUARED_LIMIT = (1 - Fraction(_MIN_SUM_NORM)**2 / 2)**2


def _flip_midpoint_side(u, v, a, b, c, midpoint):
    """Return a signed comparison of the exact magnitude to midpoint * 2**-150."""
    # Square the component (u√b + v√a) / √(2ab + 2c√ab) and clear
    # the positive denominator. Only the sign of p + q√ab matters.
    twice_square = 2 * midpoint**2
    p = ((u*u*b + v*v*a) << 300) - twice_square*a*b
    q = ((2*u*v) << 300) - twice_square*c
    if p*q >= 0:
        return p + q
    difference = p*p - q*q*a*b
    return difference if p > 0 else -difference


def _flip_direction(original: np.ndarray, flipped: np.ndarray) -> np.ndarray | None:
    """Round the unit sum's direction directly to FP32, rejecting sums at or below cutoff."""
    # Every FP32 value is an integer multiple of 2**-149. On this grid,
    # compare 2 + 2*cos(angle) to the squared cutoff without rounding.
    x = [int(math.ldexp(v, 149)) for v in original]
    y = [int(math.ldexp(v, 149)) for v in flipped]
    a = math.sumprod(x, x)
    b = math.sumprod(y, y)
    c = math.sumprod(x, y)
    limit = _COSINE_SQUARED_LIMIT
    if c < 0 and c*c * limit.denominator >= a*b * limit.numerator:
        return None

    # Scale the unit sum by √ab * 2**256. Since both lengths are at
    # least one, flooring the two roots perturbs the unscaled sum by
    # at most 2 * 2**-256 in norm. Flooring its length adds at most
    # 2**-256. Even dividing by just over 2**-50 leaves the normalized
    # error below 2**-200, well under one midpoint grid unit (2**-150).
    length_x = math.isqrt(a << 512)
    length_y = math.isqrt(b << 512)
    components = [u * length_y + v * length_x for u, v in zip(x, y)]
    length = math.isqrt(math.sumprod(components, components))
    direction = np.empty(len(x), "<f4")
    for i, (u, v, component) in enumerate(zip(x, y, components)):
        if u == v == 0:
            # The integer grid discards the sign of a pair of negative zeros.
            direction[i] = original[i] + flipped[i]
            continue
        # A nonzero negative residual must retain its sign even at zero.
        sign = u or v
        if u*v < 0:
            balance = u*u*b - v*v*a
            if balance == 0:
                direction[i] = 0.
                continue
            sign = u if balance > 0 else v

        # Rounding to the grid gives total error strictly below one unit.
        # All FP32 midpoints are integers here, so only landing on one
        # requires an exact comparison. Subnormals have step two.
        magnitude = ((abs(component) << 150) + length//2) // length
        step = 1 << max(1, magnitude.bit_length() - 24)
        lower = magnitude - magnitude % step
        midpoint = lower + step//2
        side = magnitude - midpoint
        if side == 0:
            side = _flip_midpoint_side(u, v, a, b, c, midpoint)
        round_up = side > 0 or (side == 0 and (lower // step) % 2 == 1)
        endpoint = lower + step if round_up else lower
        direction[i] = math.copysign(math.ldexp(endpoint, -150), sign)
    return direction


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
        self._probe = check

    def check(self) -> None:
        """Isolate the caller probe before validation, inference or solver work."""
        _poll(self._probe)

    def _detect(self, image: np.ndarray) -> Iterator[Detection]:
        """Visit one bounded native tile at a time after the global pass."""
        yield from self._pass(image, 0, 0, 0)
        height, width = image.shape[:2]
        if self.settings.tiles and max(width, height) > 1600:
            source = 0
            for y in origins(height):
                for x in origins(width):
                    source += 1
                    yield from self._pass(image, source, x, y)

    def _pass(
        self, image: np.ndarray, source: int, dx: int, dy: int, *, long_edge: int | None = None,
    ) -> Iterator[Detection]:
        """Invert actual rounded detector dimensions separately on each axis."""
        frame_height, frame_width = image.shape[:2]
        if source:
            image = image[dy:dy+1280, dx:dx+1280]
        height, width = image.shape[:2]
        self.check()
        edge = self.settings.long_edge if long_edge is None else long_edge
        scale = 1. if source else min(1., edge / max(width, height))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        if scale < 1:
            image = _native(cv2.resize, image, size, interpolation=cv2.INTER_AREA)
        _native(self.detector.setInputSize, size)
        self.check()
        status, rows = _native(self.detector.detect, image)
        self.check()
        if type(status) is not int or status != 1:
            raise ValueError
        if rows is None:
            return
        if type(rows) is not np.ndarray or rows.ndim != 2 or rows.shape[1] != 15 or rows.dtype != np.float32:
            raise ValueError
        sx, sy = Fraction(width, size[0]), Fraction(height, size[1])
        for row in rows:
            self.check()
            x, y, w, h, *points, score = row.tolist()
            if not all(map(math.isfinite, (x, y, w, h, score))) or not 0 <= score <= 1:
                raise ValueError
            # Require visible evidence in this pass, but clip only at photo edges.
            x, y, w, h = map(Fraction, (x, y, w, h))
            if max(0, x) >= min(size[0], x+w) or max(0, y) >= min(size[1], y+h):
                raise ValueError
            box = (max(0, dx+x*sx), max(0, dy+y*sy),
                   min(frame_width, dx+(x+w)*sx), min(frame_height, dy+(y+h)*sy))
            # alignCrop takes pixel centres, while box coordinates denote edges.
            landmarks = None
            if all(map(math.isfinite, points)):
                half = Fraction(1, 2)
                landmarks = tuple((dx+(Fraction(a)+half)*sx-half, dy+(Fraction(b)+half)*sy-half)
                                  for a, b in zip(points[::2], points[1::2]))
                if self.settings.tiles and _publish_geometry(box, landmarks)[1] is None:
                    landmarks = None
            intervals = _rounding_intervals(row[:4], sx, sy, dx, dy) if self.settings.tiles else ()
            yield Detection(box, landmarks, score, source, intervals)

    def _feature(self, crop: np.ndarray) -> np.ndarray | None:
        """Detach one SFace row before another call can overwrite it."""
        self.check()
        raw = _native(self.encoder.feature, crop)
        self.check()
        if type(raw) is not np.ndarray or raw.shape != (1, self.space.dimension) or raw.dtype != np.float32:
            return None
        # Widening a signaling NaN can raise. Keep the exact FP32 values
        # until both views are available for the cancellation check.
        if not np.isfinite(raw).all() or not raw.any():
            return None
        return raw[0].astype(np.float64)

    def _crop(self, image: np.ndarray, box, landmarks, score: float) -> np.ndarray | None:
        """Align prechecked points on the original frame for either operation."""
        self.check()
        left, top, right, bottom = box
        points = [v for point in landmarks for v in point]
        # OpenCV 5.1 alignCrop indexes (0, 4+i). A flat array may bind as a column.
        row = np.array([[left, top, right-left, bottom-top, *points, score]], np.float32)
        crop = _native(self.encoder.alignCrop, image, row)
        self.check()
        if type(crop) is not np.ndarray or crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
            return None
        return crop

    def _embedding(self, crop: np.ndarray) -> bytes | None:
        """Give both normalized views equal weight in the published vector."""
        # feature may consume and recycle the aligned crop's storage.
        mirror = _native(cv2.flip, crop, 1)
        original = self._feature(crop)
        vector = None
        if original is not None:
            flipped = self._feature(mirror)
            if flipped is not None:
                vector = _flip_direction(original, flipped)
        if vector is None:
            return None
        return vector.tobytes()

    def _observe(self, image: np.ndarray, face: Detection) -> Observation:
        """Measure quality before embedding can recycle the aligned pixels."""
        self.check()
        box, landmarks = _publish_geometry(face.box, face.landmarks)
        if landmarks is None:
            return Observation(
                box=box, score=face.score, tier="unusable", vectors={},
                missing={self.space.id: "missing-landmarks"},
            )
        crop = self._crop(image, box, landmarks, face.score)
        if crop is None:
            return Observation(
                box=box, landmarks=landmarks, score=face.score, tier="unusable",
                vectors={}, missing={self.space.id: "unaligned"},
            )
        gray = _native(cv2.cvtColor, crop, cv2.COLOR_BGR2GRAY)
        (x, y), (a, b) = landmarks[:2]
        cues = QualityCues(
            eye_distance=math.hypot(a-x, b-y), roll_degrees=math.degrees(math.atan2(b-y, a-x)),
            mean_luma=float(gray.mean()), laplacian_variance=float(_native(cv2.Laplacian, gray, cv2.CV_64F).var()),
        )
        vector = self._embedding(crop)
        return Observation(
            box=box, landmarks=landmarks, score=face.score, cues=cues,
            tier="uncertain" if vector is not None else "unusable",
            vectors={} if vector is None else {self.space.id: vector},
            missing={self.space.id: "invalid-vector"} if vector is None else {},
        )

    def frame(self, width: int, height: int, pixels: memoryview) -> np.ndarray:
        """Convert once for the current call. The session owns this BGR image."""
        self.check()
        rgb = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
        return _native(cv2.cvtColor, rgb, cv2.COLOR_RGB2BGR)

    def compatible(self, geometry: Geometry, width: int, height: int) -> bool:
        """Check stored alignment eligibility before allocating a native frame."""
        self.check()
        return (
            geometry.detector == self.profile.detector
            and geometry.preprocessing == self.profile.preprocessing
            and geometry.revision == self.settings.geometry
            and (geometry.width, geometry.height) == (width, height)
            and _validated_crop_points(geometry.box, geometry.landmarks) is not None
        )

    def reembed(self, image: np.ndarray, geometry: Geometry) -> bytes | MissingReason:
        """Embed prechecked geometry without running the detector."""
        # alignCrop reads only landmarks. The score slot is unused for stored geometry.
        crop = self._crop(image, geometry.box, geometry.landmarks, 0.)
        if crop is None:
            return "unaligned"
        vector = self._embedding(crop)
        return "invalid-vector" if vector is None else vector

    def __call__(self, width: int, height: int, pixels: memoryview):
        """Consume the validated borrowed RGB buffer and return local rows."""
        image = self.frame(width, height, pixels)
        faces = associate(self._detect(image), self.settings, self.check)
        rows = tuple((str(i), self._observe(image, face)) for i, face in enumerate(faces))
        self.check()
        return rows, ()
