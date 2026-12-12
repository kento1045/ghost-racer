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
    assert run["reward"] == -10
    summary = summarize([run])
    assert summary["takeoff_rate"] == summary["first_gate_rate"] == 0


def test_legacy_checkpoint_keeps_its_reward_and_timeout(tmp_path):
    options = json.loads(VEHICLE.read_text())
    options["TrainConfig"] = {"lambda_perc": 0.01}
    vehicle = tmp_path / "options.json"
    vehicle.write_text(json.dumps(options))
    env = RaceEnv(vehicle, COURSE)
    env.time_limit = 2.1
    run = fly(env, Idle(), seed=1)
    assert run["reason"] == "time_limit"
    assert run["reward"] == 0
    assert env.gate_bonus == 1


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
