"""Optics shared by the Gazebo camera, projection and synthetic labels."""
import numpy as np

from sim_env.circuit import RAIL, gate_axes

WIDTH, HEIGHT = 320, 240
HFOV = np.deg2rad(100)
OFFSET = np.array([0.011, 0, 0.010])  # Gazebo body FLU, metres
GATE_RGB = (21, 122, 198)
FOCAL = WIDTH / (2 * np.tan(HFOV / 2))
K = np.array([[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1.0]])


def optical_axes(tilt_deg):
    """Columns are camera right, down and forward in body FLU."""
    c, s = np.cos(np.deg2rad(tilt_deg)), np.sin(np.deg2rad(tilt_deg))
    return np.array([[0, s, c], [-1, 0, 0], [0, -c, s]])


def corners(gate):
    yaw = np.deg2rad(gate["yaw_deg"])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0])
    up = np.array([0.0, 0.0, 1.0])
    w, h = np.array(gate["opening"]) / 2
    return np.array(
        [gate["center"] + x * w * left + y * h * up for x, y in [(1, 1), (-1, 1), (-1, -1), (1, -1)]]
    )


def rail_boxes(gate):
    normal, left = gate_axes(gate)
    basis = np.column_stack((normal, left, [0.0, 0.0, 1.0]))
    w, h = np.array(gate["opening"]) / 2
    for sign in (-1, 1):
        for offset, half in (
            ([0, sign * (w + RAIL / 2), 0], [RAIL / 2, RAIL / 2, h + RAIL]),
            ([0, 0, sign * (h + RAIL / 2)], [RAIL / 2, w, RAIL / 2]),
        ):
            yield gate["center"] + basis @ offset, basis, np.array(half)


def opening_unoccluded(points, origin, course):
    """Check corner and edge-support rays against foreground rails."""
    probes = points[:, None, :] + np.linspace(0, 1, 9)[None, :, None] * (
        np.roll(points, -1, axis=0) - points
    )[:, None, :]
    rays = probes.reshape(-1, 3) - origin
    distance = np.linalg.norm(rays, axis=1)
    rays = rays / np.maximum(distance[:, None], 1e-12)
    visible = distance > .025
    for gate in course["gates"]:
        for center, basis, half in rail_boxes(gate):
            direction = rays @ basis
            direction = np.where(abs(direction) < 1e-12, 1e-12, direction)
            relative = (center - origin) @ basis
            a, b = (relative - half) / direction, (relative + half) / direction
            enter = np.maximum(.025, np.minimum(a, b).max(axis=1))
            leave = np.maximum(a, b).min(axis=1)
            visible &= ~((leave >= enter) & (enter < distance - 2 * RAIL))
    return bool(visible.all())


def project(points, origin, axes):
    camera = (points - origin) @ axes
    depth = camera[:, 2]
    return camera[:, :2] / np.maximum(depth[:, None], 1e-8) * FOCAL + K[:2, 2], depth


class AnalogVideo:
    def __init__(self, strength, seed):
        if not 0 <= strength <= 1:
            raise ValueError("noise strength must be between 0 and 1")
        self.strength = strength
        self.rng = np.random.default_rng(seed)
        self.burst = 0

    def apply(self, image):
        """Return RGB and the horizontal displacement of each scanline."""
        rows, cols = image.shape[:2]
        shifts = np.zeros(rows, dtype=int)
        if self.strength == 0:
            return image, shifts
        rng, strength = self.rng, self.strength
        if self.burst == 0 and rng.random() < 0.04 * strength:
            self.burst = int(rng.integers(2, 7))
        amplitude = strength * (15 if self.burst else 3)
        anchors = rng.normal(0, amplitude, 13)
        shifts = np.rint(np.interp(np.arange(rows), np.linspace(0, rows - 1, 13), anchors)).astype(int)
        source = np.clip(np.arange(cols) - shifts[:, None], 0, cols - 1)
        output = image[np.arange(rows)[:, None], source].astype(np.float32)
        snow = rng.normal(0, strength * (32 if self.burst else 9), (rows, cols, 1))
        self.burst = max(0, self.burst - 1)
        return np.clip(output + snow, 0, 255).astype(np.uint8), shifts
