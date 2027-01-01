"""Optional CPU-only corroboration of upright local review boxes."""

from dataclasses import dataclass
from fractions import Fraction
import math

import cv2
import numpy as np

from ._reference import _native
from .review import _over_threshold


_SUPPORTED = math.log(1.5)
_STRONG_MESH = math.log(9)


def _load(raw, check):
    """Keep backend and target local to this one frame's network."""
    check()
    net = _native(cv2.dnn.readNetFromTFLite, np.frombuffer(raw, np.uint8))
    check()
    _native(net.setPreferableBackend, cv2.dnn.DNN_BACKEND_OPENCV)
    _native(net.setPreferableTarget, cv2.dnn.DNN_TARGET_CPU)
    return net


def _infer(net, image, box, scale, edge, divisor, mean, names, shapes, check, *, mirror=False):
    """Sample pixel centres directly from upright BGR, then verify both outputs."""
    check()
    left, top, right, bottom = box
    ratio = max(right-left, bottom-top)*scale/edge
    # Edge coordinates start half a pixel before OpenCV's first sample.
    offset = ratio*(edge-1)/2
    matrix = np.array([[ratio, 0, (left+right)/2-.5-offset],
                       [0, ratio, (top+bottom)/2-.5-offset]], np.float64)
    patch = _native(cv2.warpAffine, image, matrix, (edge, edge),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if mirror:
        patch = _native(cv2.flip, patch, 1)
    blob = _native(cv2.dnn.blobFromImage, patch, scalefactor=1./divisor, mean=(mean,)*3, swapRB=True)
    _native(net.setInput, blob)
    check()
    outputs = _native(net.forward, names)
    check()
    if type(outputs) not in (list, tuple) or len(outputs) != 2:
        raise ValueError
    for array, shape in zip(outputs, shapes):
        if (type(array) is not np.ndarray or array.shape != shape or array.dtype != np.float32
                or not np.isfinite(array).all()):
            raise ValueError
    return outputs


def _localized(coords, logits, centres, scale, edge):
    """Choose the first maximum among anchors that independently fit the box."""
    xy = coords[0, :, :2] + centres
    wh = coords[0, :, 2:4].astype(np.float64)
    fits = ((np.abs(xy-edge/2).max(axis=1)*scale <= .35*edge)
            & (wh.min(axis=1)*scale >= .35*edge)
            & (wh.max(axis=1)*scale <= 1.65*edge))
    scores = np.where(fits, logits[0, :, 0], -np.inf)
    index = scores.argmax()
    return scores[index].item(), index


def _ears(edges, scale, centre, offsets):
    """Project the winning unmirrored anchor's two ear points into upright edges."""
    left, top, right, bottom = edges
    ratio = max(right-left, bottom-top)*Fraction(scale)/192
    return tuple(((left+right)/2 + (Fraction(x.item())+int(centre[0])-96)*ratio,
                  (top+bottom)/2 + (Fraction(y.item())+int(centre[1])-96)*ratio)
                 for x, y in offsets.reshape(2, 2))


@dataclass(slots=True)
class _Candidate:
    """Keep the original decision separate from the optional, frame-wide veto."""

    box: tuple
    edges: tuple
    side: Fraction
    status: str
    mesh: float
    small: bool
    ear_pairs: tuple | None = None


class Presence:
    """Load the pinned networks once per requested frame, even on empty detections."""

    def __init__(self, mesh, blaze, full_range, check):
        self.check = check
        self.mesh = _load(mesh, check)
        self.blaze = _load(blaze, check)
        self.full_range = _load(full_range, check) if full_range is not None else None
        # Short-range BlazeFace emits consecutive anchors per cell, finest grid first.
        self.centres = np.array([
            ((x+.5)*stride, (y+.5)*stride)
            for stride, repeats in ((8, 2), (16, 6))
            for y in range(128//stride) for x in range(128//stride) for _ in range(repeats)
        ], np.float64)

        if self.full_range is not None:
            self.grid = np.array([(4*x+2, 4*y+2) for y in range(48) for x in range(48)], np.float64)

    def _initial(self, image, box, side):
        """Preserve the two-model decision and share any short-range work."""
        _, confidence = _infer(self.mesh, image, box, 1.5, 192, 255, 0,
                               ("conv2d_21", "conv2d_31"), ((1, 1404, 1, 1), (1, 1, 1, 1)), self.check)
        mesh = confidence.item()
        small = self.full_range is not None and 32 <= side < 256 and mesh < 0
        if mesh >= -2 and not small:
            return "retained", mesh, False
        best = -math.inf
        for scale in (1.5, 2):
            coords, logits = _infer(self.blaze, image, box, scale, 128, 127.5, 127.5,
                                    ("regressors", "classificators"), ((1, 896, 16), (1, 896, 1)), self.check)
            score, _ = _localized(coords, logits, self.centres, scale, 128)
            best = max(best, score)
            if best >= (math.log(2) if small else _SUPPORTED):
                return "retained", mesh, False
        status = "retained" if mesh >= -2 or best >= _SUPPORTED else (
            "rejected" if side >= 256 else "inconclusive")
        return status, mesh, small

    def _full(self, image, box, scale, mirror=False, parent_edges=None):
        """Keep only the localized score and, for parents, the two ear points."""
        coords, logits = _infer(self.full_range, image, box, scale, 192, 127.5, 127.5,
                                ("reshaped_regressor_face_4", "reshaped_classifier_face_4"),
                                ((1, 2304, 16), (1, 2304, 1)), self.check, mirror=mirror)
        score, index = _localized(coords, logits, self.grid, scale, 192)
        if parent_edges is not None and score >= _SUPPORTED:
            return score, _ears(parent_edges, scale, self.grid[index], coords[0, index, 12:])
        return score, ()

    def _matches_ear(self, image, target, parents):
        """Pair the same side across both views of one qualifying parent."""
        left, top, right, bottom = target.edges
        for parent in parents:
            self.check()
            if parent.side < 2*target.side or _over_threshold(target.edges, parent.edges, 25):
                continue
            if parent.ear_pairs is None:
                # Either unsupported crop yields no pairs. Reuse even a negative result.
                _, near = self._full(image, parent.box, 2.5, parent_edges=parent.edges)
                _, far = self._full(image, parent.box, 3, parent_edges=parent.edges)
                parent.ear_pairs = tuple(zip(near, far))
            if any(all(left <= x < right and top <= y < bottom for x, y in pair)
                   for pair in parent.ear_pairs):
                return True
        return False

    def classify(self, image, boxes):
        """Finish all validation before recognition. Only strong mesh rows can be parents."""
        candidates = []
        for box in boxes:
            # Rounded subtraction can move a box across a cutoff.
            left, top, right, bottom = exact = tuple(map(Fraction, box))
            side = min(right-left, bottom-top)
            candidates.append(_Candidate(box, exact, side, *self._initial(image, box, side)))
        statuses = [row.status for row in candidates]
        if self.full_range is None:
            return statuses

        # Strong parents and weaker targets are disjoint. Share parent evidence
        # across targets and evaluate each target's four views at most once.
        parents = [row for row in candidates if row.mesh >= _STRONG_MESH]
        for i, row in enumerate(candidates):
            self.check()
            if row.status == "rejected" or row.side < 32 or row.mesh >= _STRONG_MESH:
                continue
            ear = self._matches_ear(image, row, parents)
            if row.small or ear:
                own = max(self._full(image, row.box, scale, mirror)[0]
                          for scale in (2, 3) for mirror in (False, True))
                if own < (0 if ear else math.log(.05/.95)):
                    statuses[i] = "rejected"
        return statuses
