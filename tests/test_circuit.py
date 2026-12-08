import json
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sim_env import circuit
from sim_env.build_course import build_world
from sim_env.vision import rail_boxes


LAYOUTS = Path(__file__).resolve().parents[1] / "sim_env/layouts"


def test_shared_shape_is_reloaded_and_resolved_records_stay_unchanged(tmp_path, monkeypatch):
    from web.jobs import Jobs

    config = tmp_path / "circuit.json"
    monkeypatch.setattr(circuit, "CIRCUIT_CONFIG", config)
    shape = dict(opening=[.6, .6], outer=[.8, .8], thickness=.065)
    config.write_text(json.dumps(shape))
    jobs = Jobs(tmp_path / "runs")
    courses = [circuit.load_course(LAYOUTS / name) for name in ("hairpin.json", "chicane.json")]
    for course in courses:
        for gate in course["gates"]:
            assert {k: gate[k] for k in shape} == shape
    shape.update(opening=[.7, .5], outer=[.9, .8], thickness=.02)
    config.write_text(json.dumps(shape))
    changed = circuit.load_course(LAYOUTS / "hairpin.json")
    assert jobs.snapshot()["layouts"]["hairpin"] == changed["gates"]
    assert changed["gates"][0]["opening"] == [.7, .5]
    assert changed["gates"][0]["thickness"] == .02
    assert circuit.validate_layout(courses[0]) == courses[0]
    changed["gates"][0]["opening"][0] = 1
    assert changed["gates"][1]["opening"] == [.7, .5]


@pytest.mark.parametrize("change", [
    {"outer": [.6, .8]}, {"outer": [.8, .5]}, {"thickness": 0},
    {"thickness": float("nan")}, {"opening": None}, {"extra": 1},
    {"outer": [.8, 2]},
])
def test_invalid_shared_shape_is_rejected(tmp_path, monkeypatch, change):
    config = tmp_path / "circuit.json"
    monkeypatch.setattr(circuit, "CIRCUIT_CONFIG", config)
    config.write_text(json.dumps(dict(opening=[.6, .6], outer=[.8, .8], thickness=.065) | change))
    with pytest.raises(ValueError):
        circuit.load_course(LAYOUTS / "hairpin.json")


def test_legacy_layout_keeps_its_original_geometry():
    course = json.loads((LAYOUTS / "hairpin.json").read_text())
    for gate in course["gates"]:
        gate["opening"] = [1, 1]
    original = deepcopy(course)
    assert circuit.validate_layout(course) == original
    outer, thickness = circuit.frame_dimensions(course["gates"][0])
    np.testing.assert_allclose(outer, [1.13, 1.13])
    assert thickness == .065
    course["gates"][0]["opening"] = None
    with pytest.raises(ValueError):
        circuit.validate_layout(course)


def test_rendering_collision_and_vision_use_the_same_rectangular_shape():
    course = circuit.load_course(LAYOUTS / "hairpin.json")
    gate = course["gates"][0]
    gate.update(center=[0, 0, 1], yaw_deg=0, opening=[.6, .5], outer=[.8, .9], thickness=.02)
    sdf = ET.fromstring(build_world(course, np.random.default_rng(0), False))
    link = sdf.find("world/model[@name='gate_0']/link")
    low, high = [], []
    for kind in ("collision", "visual"):
        for element in link.findall(kind):
            center = np.fromstring(element.findtext("pose"), sep=" ")[:3]
            size = np.fromstring(element.findtext("geometry/box/size"), sep=" ")
            low.append(center - size / 2)
            high.append(center + size / 2)
            assert circuit.touches_gate(center + gate["center"], gate)
    np.testing.assert_allclose(np.min(low, axis=0), [-.01, -.4, -.45])
    np.testing.assert_allclose(np.max(high, axis=0), [.01, .4, .45])
    for center, basis, half in rail_boxes(gate):
        assert circuit.touches_gate(center, gate)
        np.testing.assert_allclose(basis, np.eye(3))
        assert any(np.allclose(center - gate["center"], (a + b) / 2)
                   and np.allclose(half, (b - a) / 2) for a, b in zip(low, high))
    assert not circuit.touches_gate([0, 0, 1], gate)
    assert circuit.touches_gate([0, .39, 1], gate)
    assert not circuit.touches_gate([.07, .35, 1], gate)
    assert circuit.crossing(np.array([-.1, 0, 1]), np.array([.1, 0, 1]), gate) == 0
    assert circuit.crossing(np.array([-.1, .26, 1]), np.array([.1, .26, 1]), gate) is None
