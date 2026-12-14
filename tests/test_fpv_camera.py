import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim_env.fpv_camera import FPVCamera, FlightLog, Trajectory
from sim_env.simulator import DroneSimulator

ROOT = Path(__file__).resolve().parents[1] / "sim_env"
COURSE = json.loads((ROOT / "hairpin.json").read_text())


def test_physics_log_round_trip():
    sim = DroneSimulator(ROOT / "tinywhoop_65mm.json", 100)
    sim.update()
    log = FlightLog(COURSE, sim.model_config, 25)
    log.append(sim, 0)
    for _ in range(1000):
        sim.update()
        log.append(sim, .4)
    trajectory, meta = Trajectory.load(io.BytesIO(log.encode()))
    assert trajectory.frame_count == 600
    assert meta["course"] == COURSE and meta["tilt_deg"] == 25
    assert meta["model"] == sim.model_config
    assert trajectory.throttle[-1] == .4


def test_log_control_and_video_use_same_simulation_clock():
    sim = DroneSimulator()
    sim.update()  # Start logging after time zero.
    log = FlightLog(COURSE, sim.model_config, sim.camera_tilt_deg)
    log.append(sim, 0, armed=False)
    commands = [[1500, 1600, 1400, 1300], [1400, 1500, 1600, 1500]]
    for rc in commands:
        log.record_arm(sim.get_time(), True)
        sim.set_control(*rc)
        sim.update()
        log.append(sim, (rc[3] - 1000) / 1000, control=rc, dropped_steps=2)
        log.record_arm(sim.get_time(), False)
    with np.load(io.BytesIO(log.encode()), allow_pickle=False) as data:
        np.testing.assert_allclose(data["time"], [.01, .02, .03])
        np.testing.assert_allclose(data["frame_time"], [.01, .01 + 1/60])
        np.testing.assert_allclose(data["control_time"], [.01, .02])
        np.testing.assert_array_equal(data["control"], commands)
        np.testing.assert_array_equal(data["dropped_steps"], [0, 2, 2])
        np.testing.assert_allclose(data["arm_time"], [.01, .01, .02, .02, .03])
        np.testing.assert_array_equal(data["arm_state"], [False, True, False, True, False])


def test_shortest_arc_and_clock():
    trajectory = Trajectory([3, 4], [[0, 0, 0], [2, 0, 0]],
                            [[1, 0, 0, 0], [-.5, 0, 0, -np.sqrt(.75)]], [0, 1])
    p, q, _ = trajectory.sample(.25)
    np.testing.assert_allclose(p, [.5, 0, 0])
    np.testing.assert_allclose(q, [np.cos(np.pi/12), 0, 0, np.sin(np.pi/12)])
    with pytest.raises(ValueError):
        Trajectory([1, 1], trajectory.position, trajectory.quaternion, trajectory.throttle)


def test_rgb_motion_and_video(tmp_path, monkeypatch):
    trajectory = Trajectory([0, .1], [[0, 0, .5], [0, 1, .5]], [[1, 0, 0, 0]]*2, [.5, .5])
    options = dict(width=160, height=120, tilt_deg=10)
    camera = FPVCamera(COURSE, **options)
    frame = camera.render(trajectory, 2)
    assert frame.shape == (120, 160, 3) and frame.dtype == np.uint8
    camera.render(trajectory, 4)
    np.testing.assert_array_equal(frame, camera.render(trajectory, 2))
    clean = dict(options, noise=0, interference=0, color_bleed=0, signal_quality=1)
    sharp = FPVCamera(COURSE, exposure=0, **clean).render(trajectory, 0)
    blurred = FPVCamera(COURSE, **clean).render(trajectory, 0)
    assert np.any(sharp != blurred)
    assert np.any(np.all(sharp == COURSE["gate_rgb"], axis=2))
    other_rgb = [48, 180, 72]
    other = FPVCamera(dict(COURSE, gate_rgb=other_rgb), exposure=0, **clean).render(trajectory, 0)
    assert np.any(np.all(other == other_rgb, axis=2))
    monkeypatch.chdir(tmp_path)
    path = camera.write_video(trajectory)
    assert path.parent == tmp_path
    assert re.fullmatch(r"analog_sim_\d{8}_\d{6}_\d{6}\.mp4", path.name)
    assert camera.write_video(trajectory) != path
    video = cv2.VideoCapture(str(path))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 60
        assert sum(video.read()[0] for _ in range(7)) == 6
    finally:
        video.release()
