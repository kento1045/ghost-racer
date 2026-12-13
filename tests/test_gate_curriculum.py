import json
from pathlib import Path

import numpy as np
import pytest

from evaluate_checkpoint import fly, ground_start, summarize
from sim_env.simulator import RaceEnv


ROOT = Path(__file__).resolve().parents[1]
VEHICLE = ROOT / "sim_env/tinywhoop_65mm.json"
COURSE = ROOT / "sim_env/hairpin.json"


class Idle:
    def predict(self, obs, deterministic):
        return [0, 0, 0, -1], None


def test_ground_wait_is_a_failure():
    env = RaceEnv(VEHICLE, COURSE)
    run = fly(env, Idle(), seed=1)
    assert run["reason"] == "takeoff_failure"
    assert run["elapsed_s"] == env.takeoff_grace
    assert run["reward"] == -12
    summary = summarize([run])
    assert summary["takeoff_rate"] == summary["first_gate_rate"] == 0


@pytest.mark.parametrize("training, reason, reward", [
    ({"lambda_perc": 0.01}, "time_limit", 0),
    ({"takeoff_grace_s": 2.0}, "takeoff_failure", -10),
])
def test_legacy_checkpoint_keeps_its_reward_and_timeout(tmp_path, training, reason, reward):
    options = json.loads(VEHICLE.read_text())
    options["TrainConfig"] = training
    vehicle = tmp_path / "options.json"
    vehicle.write_text(json.dumps(options))
    env = RaceEnv(vehicle, COURSE)
    env.time_limit = 2.1
    run = fly(env, Idle(), seed=1)
    assert run["reason"] == reason
    assert run["reward"] == reward
    assert env.gate_bonus == 1


def test_takeoff_rewards_only_new_peaks_and_first_crossing_per_episode():
    env = RaceEnv(VEHICLE, COURSE)
    for _ in range(2):
        env.reset(options={"initial_state": ground_start(env, 1)})
        initial_distance = np.linalg.norm(env.centers[0] - env.simulator.get_position())
        total = peak = 0.
        # Climb a few cm, settle back on the floor, then climb past 10 cm.
        for throttle in [0] * 5 + [-1] * 15 + [0] * 20:
            _, reward, terminated, truncated, _ = env.step([0, 0, 0, throttle])
            assert not terminated and not truncated
            total += reward
            position = env.simulator.get_position()
            peak = max(peak, position[2])
            progress = initial_distance - np.linalg.norm(env.centers[0] - position)
            expected = min(peak / env.takeoff_height, 1.) + (3. if peak >= env.takeoff_height else 0.)
            assert total - progress == pytest.approx(expected)
        assert env.took_off


@pytest.mark.parametrize("height, climb_steps, scale", [(0., 0, 0.2), (0., 20, 1.), (0.05, 0, 1.)])
def test_only_ground_starts_get_reduced_penalties_before_takeoff(height, climb_steps, scale):
    env = RaceEnv(VEHICLE, COURSE, lambda_perc=0.01)
    start = dict(position=[0, 0, height], quaternion=[0, 0, 0, 1])
    env.reset(options={"initial_state": start})
    for _ in range(climb_steps):
        env.step([0, 0, 0, 0])
    before = env.simulator.get_position()
    _, reward, _, _, info = env.step([0, 0, 1, -1])
    end = env.simulator.get_position()
    progress = np.linalg.norm(env.centers[0] - before) - np.linalg.norm(env.centers[0] - end)
    camera = env._camera_penalty(end)
    angular = 0.001 * np.linalg.norm(env.simulator.get_angular_velocity())
    assert camera > 0 and angular > 0
    assert info["camera_penalty"] == pytest.approx(scale * camera)
    assert reward == pytest.approx(progress - scale * (angular + camera))


def test_crash_penalty_unchanged_during_takeoff():
    env = RaceEnv(VEHICLE, COURSE)
    env.reset(options={"initial_state": {"position": [0, 0, 0], "velocity": [0, 0, -3]}})
    _, reward, terminated, _, info = env.step([0, 0, 0, -1])
    assert terminated and info["reason"] == "ground_collision"
    assert reward == -10


def test_launch_stages_and_takeoff_tracking():
    env = RaceEnv(VEHICLE, COURSE)
    for seed in range(20):
        env.reset(seed=seed)
        assert env.target == 0
        offset = env.rotations[0].T @ (env.simulator.get_position() - env.centers[0])
        assert -0.75 <= offset[0] <= -0.35
        assert np.all(np.abs(offset[1:]) < env.opening_half)

    env.practice_first_gate = False
    ground_starts = []
    for seed in range(20):
        env.reset(seed=seed)
        ground_starts.append(env.ground_start)
    assert 0 < sum(ground_starts) < len(ground_starts)

    env.reset(options={"initial_state": ground_start(env, 1)})
    for _ in range(20):
        env.step([0, 0, 0, 0])
    assert env.took_off


def test_center_crossing_collects_gate_bonus():
    env = RaceEnv(VEHICLE, COURSE)
    env.reset(options={"initial_state": {"position": env.centers[0] - [0.005, 0, 0],
                                         "velocity": [1, 0, 0]}})
    _, reward, terminated, truncated, info = env.step([0, 0, 0, -1])
    assert not terminated and not truncated
    assert info["gate_passed"] and env.target == 1
    assert reward == pytest.approx(10 - info["gate_distance"] / env.opening_half[0])


def test_replay_preserves_evaluation_and_records_each_step():
    env = RaceEnv(VEHICLE, COURSE)
    try:
        baseline = fly(env, Idle(), seed=1)
        recorded = fly(env, Idle(), seed=1, record=True)
        frames = json.loads(json.dumps(recorded, allow_nan=False)).pop("frames")
        assert recorded.pop("frames") == frames
        assert recorded == baseline
        assert len(frames) == baseline["steps"] + 1
        assert frames[0]["p"] == baseline["start"]["position"]
        assert frames[0]["q"] == baseline["start"]["quaternion"]
        assert frames[-1]["t"] == baseline["elapsed_s"]
        assert sum(f["reward"] for f in frames) == pytest.approx(baseline["reward"])
        assert all(f["action"] == [0, 0, 0, -1] for f in frames)
    finally:
        env.close()
