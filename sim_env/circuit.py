"""Course JSON uses metres in a local Gazebo ENU frame."""
import json
from copy import deepcopy
from math import cos, dist, inf, isfinite, radians, sin
from pathlib import Path

import numpy as np

DEFAULT_COURSE = Path(__file__).with_name("course.json")
CIRCUIT_CONFIG = Path(__file__).with_name("circuit.json")
RADIUS = 0.051
LEGACY_RAIL = 0.065
SHAPE_KEYS = {"opening", "outer", "thickness"}


def vector(v, length, low, high):
    return (
        isinstance(v, list)
        and len(v) == length
        and all(type(x) in (float, int) and isfinite(x) and low <= x <= high for x in v)
    )


def frame_dimensions(gate):
    if "outer" in gate:
        return gate["outer"], gate["thickness"]
    return [v + 2 * LEGACY_RAIL for v in gate["opening"]], LEGACY_RAIL


def validate_shape(shape):
    if (
        not isinstance(shape, dict)
        or set(shape) != SHAPE_KEYS
        or not vector(shape["opening"], 2, 0.35, 2.5)
        or not vector(shape["outer"], 2, 0, inf)
        or any(o <= i for o, i in zip(shape["outer"], shape["opening"]))
        or not vector([shape["thickness"]], 1, 0, inf)
        or shape["thickness"] <= 0
    ):
        raise ValueError("ゲート形状は opening・outer・thickness をメートルで指定し、外寸は開口より大きく、厚みは正にしてください")


def validate_layout(doc):
    if (
        not isinstance(doc, dict)
        or set(doc) != {"version", "gates"}
        or type(doc["version"]) is not int
        or doc["version"] != 1
    ):
        raise ValueError("コース JSON は version=1 と gates 配列を指定してください")
    placements = doc["gates"]
    if not isinstance(placements, list) or not 6 <= len(placements) <= 16:
        raise ValueError("ゲート数は6〜16です")
    gates = []
    shared_shape = None
    for i, placement in enumerate(placements):
        if not isinstance(placement, dict) or set(placement) not in (
            {"center", "yaw_deg"}, {"center", "yaw_deg", "opening"},
            {"center", "yaw_deg"} | SHAPE_KEYS,
        ):
            raise ValueError(f"{i+1}番のゲート設定が不正です")
        g = deepcopy(placement)
        if "opening" not in g:
            if shared_shape is None:
                shared_shape = json.loads(CIRCUIT_CONFIG.read_text())
                validate_shape(shared_shape)
            g.update(deepcopy(shared_shape))
        if "outer" in g:
            validate_shape({key: g[key] for key in SHAPE_KEYS})
        if not vector(g["opening"], 2, 0.35, 2.5):
            raise ValueError(f"{i+1}番の開口寸法が範囲外です")
        outer, _ = frame_dimensions(g)
        if (
            not vector(g["center"], 3, -inf, inf)
            or any(abs(v) > 20 for v in g["center"][:2])
            or not vector(g["opening"], 2, 0.35, 2.5)
            or not vector([g["yaw_deg"]], 1, -360, 360)
            or g["center"][2] <= outer[1] / 2
        ):
            raise ValueError(f"{i+1}番の位置・向き・開口寸法が範囲外です。下枠は床より上に配置してください")
        gates.append(g)
    if any(dist(g["center"][:2], gates[i - 1]["center"][:2]) < 0.40 for i, g in enumerate(gates)):
        raise ValueError("連続するゲートの水平間隔は0.4 m以上必要です")
    return {"version": doc["version"], "gates": gates}


def load_course(path=DEFAULT_COURSE):
    return validate_layout(json.loads(Path(path).read_text()))


def bounds(course):
    lower, upper = [], []
    for gate in course["gates"]:
        center = np.array(gate["center"])
        normal, left = gate_axes(gate)
        (width, height), thickness = frame_dimensions(gate)
        half_xy = (np.abs(normal[:2]) * thickness + np.abs(left[:2]) * width) / 2
        margin = np.maximum(2.5, half_xy + 0.8)
        lower.append([*(center[:2] - margin), 0.0])
        upper.append([*(center[:2] + margin), max(3.4, center[2] + height / 2 + 0.8)])
    return np.array([np.min(lower, axis=0), np.max(upper, axis=0)])


def gate_axes(gate):
    yaw = radians(gate["yaw_deg"])
    return np.array([cos(yaw), sin(yaw), 0.0]), np.array([-sin(yaw), cos(yaw), 0.0])


def frame_boxes(gate):
    """Yield name, size and centre in the gate's forward/left/up frame."""
    w, h = gate["opening"]
    (outer_w, outer_h), thickness = frame_dimensions(gate)
    side, bar = (outer_w - w) / 2, (outer_h - h) / 2
    for sign in (-1, 1):
        yield f"post_{sign}", (thickness, side, outer_h), (0, sign * (w + side) / 2, 0)
        yield f"bar_{sign}", (thickness, w, bar), (0, 0, sign * (h + bar) / 2)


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
    local = np.stack((offset @ normal, offset @ left, offset[..., 2]), axis=-1)
    for _, size, center in frame_boxes(gate):
        distance = np.maximum(0.0, np.abs(local - center) - np.array(size) / 2)
        if np.any(np.sum(distance**2, axis=-1) <= RADIUS**2):
            return True
    return False
