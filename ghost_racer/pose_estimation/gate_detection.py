"""Detect gate openings in RGB frames. Emit complete clockwise quadrilaterals."""
from dataclasses import dataclass

import cv2
import numpy as np

from sim_env.fpv_camera import gate_rgb


@dataclass
class Detection:
    # Cyclic image order. The map matcher resolves the physical corner identities.
    corners: np.ndarray
    confidence: np.ndarray
    visible: np.ndarray


def color_bins(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hsv[:, :, 0].astype(np.int32) * 32 + hsv[:, :, 1] // 8


class GateDetector:
    def __init__(self, model=None, course=None):
        self.rgb = gate_rgb({} if course is None else course)
        self.table = None
        if model is not None:
            self.table = np.load(model, allow_pickle=False)
            if self.table.shape != (180 * 32,) or not np.isfinite(self.table).all():
                raise ValueError("Invalid gate colour model")

    def mask(self, rgb):
        if self.table is None:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hue = int(cv2.cvtColor(np.uint8([[self.rgb]]), cv2.COLOR_RGB2HSV)[0, 0, 0])
            mask = cv2.inRange(hsv, (hue - 13, 65, 20), (hue + 13, 255, 255))
        else:
            mask = (self.table[color_bins(rgb)] >= 0.5).astype(np.uint8) * 255
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def detect(self, rgb):
        mask = self.mask(rgb)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        if hierarchy is None:
            return result
        for i, contour in enumerate(contours):
            # Odd-depth contours enclose holes, including gates seen through gates.
            parent = hierarchy[0, i, 3]
            depth = 0
            while parent >= 0:
                depth += 1
                parent = hierarchy[0, parent, 3]
            area = cv2.contourArea(contour)
            if depth % 2 == 0 or area < 50:
                continue
            quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
            if len(quad) == 4 and cv2.isContourConvex(quad):
                fit = area / max(cv2.contourArea(quad), 1)
                points = quad[:, 0].astype(float)
                # Score each corner using the contour support along its two edges.
                edges = []
                for a, b in zip(points, np.roll(points, -1, axis=0)):
                    probes = a + np.linspace(0.1, 0.9, 9)[:, None] * (b - a)
                    residual = np.mean([abs(cv2.pointPolygonTest(contour, tuple(p), True)) for p in probes])
                    edges.append(1 / (1 + residual))
                confidence = np.minimum(edges, np.roll(edges, 1)) * min(fit, 1 / fit)
                visible = ((points > 0) & (points < [mask.shape[1] - 1, mask.shape[0] - 1])).all(axis=1)
                result.append(Detection(points, confidence, visible))
        return result
