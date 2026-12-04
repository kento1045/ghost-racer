"""Train the PPO pilot or evaluate its exported actor in Gazebo + Betaflight SITL."""
from dataclasses import asdict
from functools import partial
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess
from uuid import uuid4

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ghost_racer.model import Actor, HIDDEN
from learning.config import load_config, parameters_dict, save_config
from learning.evaluate import evaluate, save_json
from learning.env import GateEnv
from learning.warm_start import initialize_approach
from sim_env.circuit import load_course
from sim_env.client import ROOT


def existing_env(env):
    return env


def report_training_step(on_progress, context, _globals):
    on_progress(context["self"].num_timesteps, 0, 0)
    return True


def train(env, config, output, on_progress):
    # PPO samples symmetric sticks. Both the wrapper and the export map the
    # fourth stick to a physical throttle of [0, 1].
    limits = np.ones(4, dtype=np.float32)
    wrapped = gym.wrappers.RescaleAction(Monitor(env), -limits, limits)
    normalized = VecNormalize(DummyVecEnv([partial(existing_env, wrapped)]), norm_reward=False)
    try:
        ppo = asdict(config.settings.ppo)
        log_std = ppo.pop("log_std_init")
        model = PPO(
            "MlpPolicy",
            normalized,
            policy_kwargs={
                "net_arch": dict(pi=list(HIDDEN), vf=list(HIDDEN)),
                "activation_fn": torch.nn.Tanh,
                "log_std_init": log_std,
            },
            n_steps=config.rollout_steps,
            batch_size=config.batch_size,
            **ppo,
            seed=config.seed,
            verbose=0,
            device="cpu",
        )
        initialize_approach(model.policy, normalized, config.seed)

        callback = partial(report_training_step, on_progress) if on_progress else None
        model.learn(config.steps, callback=callback)
        output.mkdir(parents=True, exist_ok=True)
        manifest = dict(course=str(config.course), seed=config.seed, steps=model.num_timesteps,
                        truth_steps=config.truth_steps, rollout_steps=config.rollout_steps, batch_size=config.batch_size,
                        laps=env.laps, seconds=env.max_seconds, max_steps=env.max_steps, settings=parameters_dict(config.settings))
        (output / "training.json").write_text(json.dumps(manifest, indent=2))
        model.save(output / "ppo.zip")
        normalized.save(output / "normalize.pkl")
        actor = Actor.from_ppo(model.policy, normalized)
        with NamedTemporaryFile(dir=output, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                torch.save(actor.state_dict(), temporary)
                temporary.flush()
                path.replace(output / "actor.pt")
            finally:
                path.unlink(missing_ok=True)
    finally:
        normalized.close()


def model_directory(parent):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return parent / f"{stamp}_{uuid4().hex[:8]}"


def run_training(config_path, on_progress=None):
    """Train and evaluate the saved actor. Progress receives (step, episode, gates_passed)."""
    config = load_config(config_path)
    return train_and_evaluate(config, on_progress)


def train_and_evaluate(config, on_progress=None):
    output = config.output or model_directory(ROOT / "runs/models")
    course = load_course(config.course)
    subprocess.run([ROOT / "sim_env/scripts/build.sh", "--ensure"], check=True)
    torch.set_num_threads(1)
    env = GateEnv(
        course, truth_steps=config.truth_steps, airframe=asdict(config.settings.airframe),
        betaflight=asdict(config.settings.betaflight), laps=config.laps, max_seconds=config.seconds,
        max_steps=config.max_steps, mock_config=config.settings.mock,
    )
    try:
        train(env, config, output, on_progress)
    finally:
        env.close()
    save_config(output / "config.json", config)
    report = evaluate(config, output / "actor.pt", source=config.source, on_progress=on_progress)
    save_json(output / "evaluation.json", report)
    return output, report
