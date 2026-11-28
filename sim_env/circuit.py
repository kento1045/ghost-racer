"""Course JSON uses metres in a local Gazebo ENU frame."""
import json
from math import cos, dist, inf, isfinite, radians, sin
from pathlib import Path

import numpy as np

DEFAULT_COURSE = Path(__file__).with_name("course.json")
RADIUS = 0.051
RAIL = 0.065


def vector(v, length, low, high):
    return (
        isinstance(v, list)
        and len(v) == length
        and all(type(x) in (float, int) and isfinite(x) and low <= x <= high for x in v)
    )


def validate_layout(doc):
    if (
        not isinstance(doc, dict)
        or set(doc) != {"version", "gates"}
        or type(doc["version"]) is not int
        or doc["version"] != 1
    ):
        raise ValueError("コース JSON は version=1 と gates 配列を指定してください")
    gates = doc["gates"]
    if not isinstance(gates, list) or not 6 <= len(gates) <= 16:
        raise ValueError("ゲート数は6〜16です")
    for i, g in enumerate(gates):
        if (
            not isinstance(g, dict)
            or set(g) != {"center", "yaw_deg", "opening"}
            or not vector(g["center"], 3, -inf, inf)
            or any(abs(v) > 20 for v in g["center"][:2])
            or not vector(g["opening"], 2, 0.35, 2.5)
            or not vector([g["yaw_deg"]], 1, -360, 360)
            or g["center"][2] <= g["opening"][1] / 2 + 0.065
        ):
            raise ValueError(f"{i+1}番の位置・向き・開口寸法が範囲外です。下枠は床より上に配置してください")
    if any(dist(g["center"][:2], gates[i - 1]["center"][:2]) < 0.40 for i, g in enumerate(gates)):
        raise ValueError("連続するゲートの水平間隔は0.4 m以上必要です")
    return doc


def load_course(path=DEFAULT_COURSE):
    return validate_layout(json.loads(Path(path).read_text()))


def bounds(course):
    centers = np.array([gate["center"] for gate in course["gates"]])
    ceiling = max(g["center"][2] + g["opening"][1] / 2 for g in course["gates"])
    return np.array(
        [
            [*(centers[:, :2].min(axis=0) - 2.5), 0.0],
            [*(centers[:, :2].max(axis=0) + 2.5), max(3.4, ceiling + 0.8)],
        ]
    )


def gate_axes(gate):
    yaw = radians(gate["yaw_deg"])
    return np.array([cos(yaw), sin(yaw), 0.0]), np.array([-sin(yaw), cos(yaw), 0.0])


def launch(course, rng):
    """Sample an approach, excluding the physical frames of all gates."""
    gates = course["gates"]
    for _ in range(100):
        index = int(rng.integers(len(gates)))
        gate = gates[index]
        forward, left = gate_axes(gate)
        position = (
            gate["center"] - rng.uniform(0.65, 1.5) * forward + rng.uniform(-0.35, 0.35) * left
        )
        position[2] = max(0.2, position[2] + rng.uniform(-0.2, 0.2))
        if any(touches_gate(position, g) for g in gates):
            continue
        rpy = rng.uniform([-0.08, -0.08, -0.25], [0.08, 0.08, 0.25])
        rpy[2] += radians(gate["yaw_deg"])
        return index, dict(
            pose=[*position, *rpy],
            velocity=rng.uniform(-0.2, 0.2, 3).tolist(),
            rates=rng.uniform(-0.15, 0.15, 3).tolist(),
        )
    raise ValueError("Could not find a clear launch position")


def crossing(start, end, gate):
    """Offset from the opening centre at a forward, fully clear crossing."""
    normal, left = gate_axes(gate)
    start_offset = start - gate["center"]
    before, travel = start_offset @ normal, (end - start) @ normal
    if before >= 0 or before + travel < 0:
        return None
    offset = start_offset - (before / travel) * (end - start)
    lateral, height = offset @ left, offset[2]
    w, h = gate["opening"]
    if abs(lateral) + RADIUS < w / 2 and abs(height) + RADIUS < h / 2:
        return float(np.hypot(lateral, height))
    return None


def touches_gate(positions, gate):
    """Check the vehicle sphere against the four rail boxes at each physics tick."""
    normal, left = gate_axes(gate)
    offset = np.asarray(positions) - gate["center"]
    depth = np.maximum(0.0, np.abs(offset @ normal) - RAIL / 2)
    y, z = np.abs(offset @ left), np.abs(offset[..., 2])
    w, h = np.array(gate["opening"]) / 2
    side = (
        np.maximum(0.0, np.abs(y - w - RAIL / 2) - RAIL / 2) ** 2
        + np.maximum(0.0, z - h - RAIL) ** 2
    )
    bar = np.maximum(0.0, np.abs(z - h - RAIL / 2) - RAIL / 2) ** 2 + np.maximum(0.0, y - w) ** 2
    return bool(np.any(depth**2 + np.minimum(side, bar) <= RADIUS**2))
