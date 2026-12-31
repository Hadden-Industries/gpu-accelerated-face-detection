"""Optional CPU-only corroboration of upright local review boxes."""

from fractions import Fraction
import math

import cv2
import numpy as np

from ._reference import _native


def _load(raw, check):
    """Keep backend and target local to this one frame's network."""
    check()
    net = _native(cv2.dnn.readNetFromTFLite, np.frombuffer(raw, np.uint8))
    check()
    _native(net.setPreferableBackend, cv2.dnn.DNN_BACKEND_OPENCV)
    _native(net.setPreferableTarget, cv2.dnn.DNN_TARGET_CPU)
    return net


def _infer(net, image, box, scale, edge, divisor, mean, names, shapes, check):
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


class Presence:
    """Load both pinned networks once per requested frame, even on empty detections."""

    def __init__(self, mesh, blaze, check):
        self.check = check
        self.mesh = _load(mesh, check)
        self.blaze = _load(blaze, check)
        # Short-range BlazeFace emits consecutive anchors per cell, finest grid first.
        self.centres = np.array([
            ((x+.5)*stride, (y+.5)*stride)
            for stride, repeats in ((8, 2), (16, 6))
            for y in range(128//stride) for x in range(128//stride) for _ in range(repeats)
        ], np.float64)

    def classify(self, image, box):
        """Veto only large unsupported detections to spare small faces in this trial."""
        _, confidence = _infer(self.mesh, image, box, 1.5, 192, 255, 0,
                               ("conv2d_21", "conv2d_31"), ((1, 1404, 1, 1), (1, 1, 1, 1)), self.check)
        if confidence.item() >= -2:
            return "retained"
        for scale in (1.5, 2):
            coords, logits = _infer(self.blaze, image, box, scale, 128, 127.5, 127.5,
                                    ("regressors", "classificators"), ((1, 896, 16), (1, 896, 1)), self.check)
            # A nearby face should not rescue this box. Require all tests on one anchor.
            xy = coords[0, :, :2] + self.centres
            wh = coords[0, :, 2:4].astype(np.float64)
            if np.any((logits[0, :, 0].astype(np.float64) >= math.log(1.5))
                      & (np.abs(xy-64).max(axis=1)*scale <= .35*128)
                      & (wh.min(axis=1)*scale >= .35*128)
                      & (wh.max(axis=1)*scale <= 1.65*128)):
                return "retained"
        # A rounded subtraction can turn a just-under-256 side into a veto.
        left, top, right, bottom = map(Fraction, box)
        return "rejected" if min(right-left, bottom-top) >= 256 else "inconclusive"
