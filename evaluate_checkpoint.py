"""Evaluate a train.py PPO checkpoint over 50 reproducible ground starts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np
from stable_baselines3 import PPO

from sim_env.simulator import RaceEnv


def ground_start(env, seed):
    rng = np.random.default_rng(seed)
    center = env.centers[0]
    forward, left = env.rotations[0, :, :2].T
    for _ in range(1000):
        position = center - forward * rng.uniform(0.7, 1.3) + left * rng.uniform(-0.3, 0.3)
        position[2] = 0.
        if (np.all(position >= env.arena_min) and np.all(position <= env.arena_max)
                and (position - center) @ forward < 0 and not env._hits_frame(position, position)):
            yaw = np.arctan2(forward[1], forward[0]) + rng.uniform(-np.pi / 4, np.pi / 4)
            return dict(position=position.tolist(), quaternion=[np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
    raise ValueError("No valid ground start in front of the first gate.")


def fly(env, model, seed):
    start = ground_start(env, seed)
    obs, _ = env.reset(seed=seed, options={"target": 0, "initial_state": start})
    sim = env.simulator
    speeds, accelerations, jerks, gate_distances = [], [], [], []
    reward_sum = 0.
    first_gate = None
    previous_accel = sim.body_accel_z
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        speeds.append(float(np.linalg.norm(sim.get_velocity())))
        accelerations.append(abs(sim.body_accel_z))
        jerks.append(abs(sim.body_accel_z - previous_accel) / sim.dt)
        previous_accel = sim.body_accel_z
        if info["gate_passed"]:
            gate_distances.append(info["gate_distance"])
            if first_gate is None:
                first_gate = sim.get_time()
        if len(gate_distances) == 2 * len(env.gates):
            reason = "finished"
            break
        if terminated or truncated:
            reason = info["reason"]
            break

    run = dict(seed=seed, start=start, reason=reason, gates_passed=len(gate_distances),
               steps=len(speeds), reward=reward_sum, elapsed_s=sim.get_time(), first_gate_s=first_gate)
    if reason == "finished":
        metrics = dict(finish_s=sim.get_time(), first_gate_s=first_gate,
                       first_to_finish_s=sim.get_time() - first_gate)
        for name, values in (("speed_m_s", speeds), ("abs_body_az_m_s2", accelerations),
                             ("abs_body_jerk_z_m_s3", jerks), ("gate_distance_m", gate_distances)):
            metrics["mean_" + name] = mean(values)
            metrics["max_" + name] = max(values)
        run["finish_metrics"] = metrics
    return run


def summarize(runs):
    reasons = Counter(run["reason"] for run in runs)
    finished = [run["finish_metrics"] for run in runs if run["reason"] == "finished"]
    crashes = sum(reasons[key] for key in ("gate_collision", "ground_collision", "out_of_bounds"))
    return dict(episodes=len(runs), reasons=dict(reasons), mean_reward=mean(r["reward"] for r in runs),
                mean_steps=mean(r["steps"] for r in runs), mean_gates=mean(r["gates_passed"] for r in runs),
                crash_rate=crashes / len(runs), finish_rate=len(finished) / len(runs),
                mean_finish_seconds=mean(m["finish_s"] for m in finished) if finished else None,
                finisher_averages={k: mean(m[k] for m in finished) for k in finished[0]} if finished else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--course", type=Path, default=Path(__file__).parent / "sim_env/hairpin.json")
    args = parser.parse_args()
    options = args.checkpoint.parent / "options.json"
    config = json.loads(options.read_text())
    env = RaceEnv(options, args.course, lambda_perc=config.get("TrainConfig", {}).get("lambda_perc", 0.0))
    try:
        model = PPO.load(args.checkpoint, device="cpu")
        runs = [fly(env, model, seed) for seed in range(1, 51)]
        print(json.dumps(dict(checkpoint=str(args.checkpoint), course=str(args.course),
                              target_gates=2 * len(env.gates), summary=summarize(runs), runs=runs),
                         allow_nan=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
