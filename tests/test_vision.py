from dataclasses import replace
from pathlib import Path

import numpy as np

from ghost_racer.pose_estimation.ekf import EKFConfig, EKFEstimator, EKFState, _rot
from ghost_racer.pose_estimation.gate_detection import Detection, GateDetector
from ghost_racer.pose_estimation.gate_tracking import match_gate_lines
from ghost_racer.pose_estimation.pnp import camera_in_world, match_pose
from learning.gate_detector import fit, teacher
from sim_env.circuit import launch, load_course
from sim_env.race import state_from_launch
from sim_env.vision import AnalogVideo, GATE_RGB, HEIGHT, WIDTH, corners, project


def test_labels_follow_scanlines_and_learned_and_baseline_openings_match():
    gate = dict(center=[1.7, 0, 0.8], yaw_deg=0, opening=[1.0, 1.0])
    course = {"gates": [gate]}
    state = EKFState(
        position=np.array([0.0, 0.0, -0.8]), orientation=np.array([2**-0.5, 0.0, 0.0, 2**-0.5])
    )
    clean, _ = teacher(course, state, 0, np.zeros(HEIGHT, dtype=int))
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[clean] = GATE_RGB
    assert np.array_equal(AnalogVideo(0, 123).apply(rgb)[0], rgb)
    noisy, shifts = AnalogVideo(0.6, 123).apply(rgb)
    mask, labels = teacher(course, state, 0, shifts)
    # The warped RGB and geometry refer to the same scanlines.
    assert np.mean(noisy[:, :, 2][mask]) > 175
    assert len(labels) == 1
    table = fit([(noisy, mask, labels, state)])
    trained = GateDetector()
    trained.table = table
    for detector in [GateDetector(), trained]:
        detections = detector.detect(noisy)
        assert len(detections) == 1
        position, _ = match_pose(detections, course, state, 0)
        assert np.linalg.norm(position - state.position) < 0.15


def test_camera_projection_respects_pitch_and_gate_order():
    gate = dict(center=[1.5, 0.0, 1.0], yaw_deg=0, opening=[0.8, 0.8])
    state = EKFState(
        position=np.array([0.0, 0.0, -1.0]), orientation=np.array([2**-0.5, 0.0, 0.0, 2**-0.5])
    )
    pixels, z = project(corners(gate), *camera_in_world(state, 0))
    tilted, _ = project(corners(gate), *camera_in_world(state, 20))
    assert np.all(z > 0)
    assert pixels[0, 0] < pixels[1, 0] and pixels[0, 1] < pixels[3, 1]
    assert tilted.mean(axis=0)[1] > pixels.mean(axis=0)[1]


def test_clipped_and_occluded_openings_do_not_correct_pose():
    course = load_course(Path(__file__).resolve().parents[1] / "sim_env/layouts/hairpin.json")
    _, initial = launch(course, np.random.default_rng(7))
    state = state_from_launch(initial, 0)
    mask, _ = teacher(course, state, 40, np.zeros(HEIGHT, dtype=int))
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[mask] = GATE_RGB
    detections = GateDetector().detect(rgb)
    assert detections
    assert match_pose(detections, course, state, 40) is None


def test_camera_tilt_does_not_make_front_facing_gate_pose_well_conditioned():
    gate = dict(center=[1.5, 0, 1.02], yaw_deg=0, opening=[.6, .6])
    state = EKFState(
        position=np.array([0., 0., -1.]), orientation=np.array([2**-.5, 0., 0., 2**-.5])
    )
    for tilt in (0, 30):
        pixels, _ = project(corners(gate), *camera_in_world(state, tilt))
        pixels += [[.3, -.4], [-.5, .6], [.4, .2], [-.2, -.4]]
        detection = Detection(pixels, np.ones(4), np.ones(4, dtype=bool))
        position, orientation = match_pose([detection], {"gates": [gate]}, state, tilt)
        assert orientation is None
        assert np.linalg.norm(position - state.position) < .02


def test_foreground_rail_between_visible_corners_rejects_opening():
    gate = dict(center=[2, 0, 1], yaw_deg=0, opening=[1, 1])
    foreground = dict(center=[1, 0, 1.47], yaw_deg=0, opening=[.35, .35])
    state = EKFState(
        position=np.array([0., 0., -1.]), orientation=np.array([2**-.5, 0., 0., 2**-.5])
    )
    pixels, _ = project(corners(gate), *camera_in_world(state, 0))
    detection = Detection(pixels, np.ones(4), np.ones(4, dtype=bool))
    assert match_pose([detection], {"gates": [gate, foreground]}, state, 0) is None


def test_partial_gate_edges_correct_pose_and_replay_delayed_measurements():
    course = {"gates": [dict(center=[1.7, 0, .8], yaw_deg=0, opening=[1, 1])]}
    truth = EKFState(
        position=np.array([0., 0., -.8]), orientation=np.array([2**-.5, 0., 0., 2**-.5]),
        is_valid=True,
    )
    prior = replace(truth, position=truth.position + [.03, -.025, .02], velocity=np.zeros(3))
    mask, labels = teacher(course, truth, 40, np.zeros(HEIGHT, dtype=int))
    assert not labels
    measurement = match_gate_lines(mask.astype(np.uint8) * 255, course, prior, 40)
    assert measurement is not None
    assert match_gate_lines(np.zeros((HEIGHT, WIDTH), np.uint8), course, prior, 40) is None
    chronological, delayed = [EKFEstimator(EKFConfig()) for _ in range(2)]
    acceleration = _rot(truth.orientation).T @ [0, 0, -9.80665]
    for ekf in (chronological, delayed):
        ekf.reset(prior)
        ekf.update_imu(acceleration, [0, 0, 0], .01)
        ekf.update_imu(acceleration, [0, 0, 0], .02)
    assert chronological.update_gate_lines(**measurement, timestamp=.015)
    for ekf in (chronological, delayed):
        ekf.update_imu(acceleration, [0, 0, 0], .03)
    assert chronological.update_gate_lines(**measurement, timestamp=.025)
    assert delayed.update_gate_lines(**measurement, timestamp=.015)
    assert delayed.update_gate_lines(**measurement, timestamp=.025)
    first, second = chronological.get_state(), delayed.get_state()
    for field in ("position", "velocity", "orientation", "covariance"):
        np.testing.assert_allclose(getattr(first, field), getattr(second, field), atol=1e-12)
    assert np.linalg.norm(first.position - truth.position) < np.linalg.norm(prior.position - truth.position)
    assert np.linalg.eigvalsh(first.covariance).min() > -1e-12


def test_edge_matching_uses_configured_outer_size_and_thickness():
    gate = dict(center=[1.7, 0, .8], yaw_deg=0, opening=[1, 1],
                outer=[1.4, 1.3], thickness=.02)
    course = {"gates": [gate]}
    state = EKFState(
        position=np.array([0., 0., -.8]), orientation=np.array([2**-.5, 0., 0., 2**-.5]),
        is_valid=True,
    )
    mask, _ = teacher(course, state, 40, np.zeros(HEIGHT, dtype=int))
    measurement = match_gate_lines(mask.astype(np.uint8) * 255, course, state, 40)
    assert measurement is not None
    points = measurement["points"]
    # NED east is the gate's ENU forward axis; edges lie on its two faces.
    np.testing.assert_allclose(np.abs(points[:, 1] - 1.7), .01)
    assert np.any(np.isclose(np.abs(points[:, 0]), .7))
    assert np.any(np.isclose(np.abs(points[:, 2] + .8), .65))


def test_runtime_partial_gates_keep_camera_imu_estimate_valid():
    import os
    import pytest

    if os.environ.get("GHOST_RACER_INTEGRATION") != "1":
        pytest.skip("Enable the Gazebo/SITL integration tests")
    from learning.config import AirframeConfig
    from sim_env.client import Simulator
    from sim_env.perception import SensorEstimator
    from sim_env.race import state_from_truth

    course = load_course(Path(__file__).resolve().parents[1] / "sim_env/layouts/hairpin.json")
    initial = dict(pose=[0, 0, 1, 0, 0, 0], velocity=[0, 0, 0], rates=[0, 0, 0])
    sticks = np.array([0., 0., 0., .55])
    sim = Simulator()
    corrections = 0
    try:
        sample = sim.reset(
            course=course, launch=initial, seed=7, randomize=False, camera=True, noise=.35,
            action=sticks.tolist(), airframe=AirframeConfig(camera_tilt_deg=40).simulator_parameters(),
        )
        pipeline = SensorEstimator(course, 40, state_from_launch(initial, sample["timestamp"]))
        for step in range(250):
            sample = sim.step(sticks)
            state, _, accepted = pipeline.update(sample)
            corrections += accepted
            if step >= 10:
                assert state.is_valid
                assert np.linalg.norm(state.position - state_from_truth(sample).position) < .15
        assert corrections > 75
    finally:
        sim.close()


def test_runtime_camera_clock_and_reset():
    """Opt-in physics test including binary frames and delayed samples across reset."""
    import os

    import pytest

    if os.environ.get("GHOST_RACER_INTEGRATION") != "1":
        pytest.skip("Enable the Gazebo/SITL integration tests")
    from sim_env.circuit import launch, load_course
    from sim_env.client import Simulator

    sim = Simulator()
    sticks = np.array([0.0, 0.0, 0.0, 0.35])
    course = load_course()
    _, initial = launch(course, np.random.default_rng(11))
    try:
        for seed in [11, 12]:
            first = sim.reset(
                course=course,
                launch=initial,
                seed=seed,
                randomize=False,
                camera=True,
                noise=0,
                action=sticks.tolist(),
                delays_ms={"sticks": 24},
            )
            start = first["timestamp"]
            video_times, imu_times = [], []
            for step in range(1, 51):
                sample = sim.step(sticks)
                now = sample["timestamp"]
                assert now - start == pytest.approx(0.01 * step)
                for frame in sample["frames"]:
                    assert frame["rgb"].shape == (HEIGHT, WIDTH, 3)
                    assert frame["sequence"] == len(video_times) + 1
                    assert start < frame["timestamp"] <= now - 0.035 + 1e-8
                    video_times.append(frame["timestamp"])
                for imu in sample["imu"]:
                    assert start < imu["timestamp"] <= now - 0.012 + 1e-8
                    imu_times.append(imu["timestamp"])
            assert 26 <= len(video_times) <= 29
            assert 20 <= len(imu_times) <= 22
            assert np.all(np.diff(video_times) > 0)
            assert np.all(np.diff(imu_times) > 0)
    finally:
        sim.close()
