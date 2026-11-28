"""Train the PPO pilot or evaluate its exported actor in Gazebo + Betaflight SITL."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ghost_racer.model import Actor, HIDDEN
from ghost_racer.pose_estimation.ekf import MockEKFConfig
from learning.env import GateEnv
from learning.warm_start import initialize_approach
from sim_env.circuit import DEFAULT_COURSE, load_course
from sim_env.client import ROOT
from learning.settings import resolve_settings


def train(env, args):
    # PPO samples symmetric sticks. Both the wrapper and the export map the
    # fourth stick to a physical throttle of [0, 1].
    limits = np.ones(4, dtype=np.float32)
    wrapped = gym.wrappers.RescaleAction(Monitor(env), -limits, limits)
    normalized = VecNormalize(DummyVecEnv([lambda: wrapped]), norm_reward=False)
    try:
        ppo = args.settings["ppo"].copy()
        log_std = ppo.pop("log_std_init")
        model = PPO(
            "MlpPolicy",
            normalized,
            policy_kwargs={
                "net_arch": dict(pi=list(HIDDEN), vf=list(HIDDEN)),
                "activation_fn": torch.nn.Tanh,
                "log_std_init": log_std,
            },
            n_steps=args.rollout_steps,
            batch_size=args.batch_size,
            **ppo,
            seed=args.seed,
            verbose=0,
            device="cpu",
        )
        initialize_approach(model.policy, normalized, args.seed)

        def report_step(context, _globals):
            print(f"STEP {context['self'].num_timesteps} 0", flush=True)
            return True

        model.learn(args.steps, callback=report_step if args.progress else None)
        args.output.mkdir(parents=True, exist_ok=True)
        manifest = dict(course=str(args.course), seed=args.seed, steps=model.num_timesteps,
                        truth_steps=args.truth_steps, rollout_steps=args.rollout_steps, batch_size=args.batch_size,
                        laps=env.laps, seconds=env.max_seconds, max_steps=env.max_steps, settings=args.settings)
        (args.output / "training.json").write_text(json.dumps(manifest, indent=2))
        model.save(args.output / "ppo.zip")
        normalized.save(args.output / "normalize.pkl")
        actor = Actor.from_ppo(model.policy, normalized)
        with NamedTemporaryFile(dir=args.output, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                torch.save(actor.state_dict(), temporary)
                temporary.flush()
                path.replace(args.output / "actor.pt")
            finally:
                path.unlink(missing_ok=True)
    finally:
        normalized.close()


def main():
    if sys.argv[1:2] == ["evaluate"]:
        from evaluation.evaluate import main as evaluate
        return evaluate(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--course", type=Path, default=DEFAULT_COURSE)
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--laps", type=int, default=1)
    training.add_argument("--seconds", type=float, default=None)
    training.add_argument("--max-steps", type=int, default=None)
    training.add_argument("--settings", default="{}", help="JSON object with airframe, betaflight, mock and ppo settings")
    training.add_argument("--mock-config", type=Path, help="JSON overrides for MockEKFConfig")
    training.add_argument("--progress", action="store_true")
    training.add_argument("--steps", type=int, default=8192)
    training.add_argument(
        "--truth-steps",
        type=int,
        default=2048,
        help="Switch to randomized episodes after this many training steps",
    )
    training.add_argument("--rollout-steps", type=int, default=2048)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    try:
        settings = resolve_settings(json.loads(args.settings))
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= args.laps <= 100:
        parser.error("目標周回数は1〜100です")
    if args.seconds is None:
        args.seconds = 30 * args.laps
    if args.max_steps is None:
        args.max_steps = 1500 * args.laps
    if args.seed < 0 or not np.isfinite(args.seconds) or args.seconds <= 0 or args.max_steps < 1:
        parser.error("Expected a nonnegative seed and positive episode limits")
    if args.command == "train" and (
        args.steps < 1 or args.truth_steps < 0 or not 2 <= args.batch_size <= args.rollout_steps
    ):
        parser.error("Expected steps > 0, truth-steps >= 0 and 2 <= batch-size <= rollout-steps")
    course = load_course(args.course)
    config = MockEKFConfig(**(settings["mock"] | (json.loads(args.mock_config.read_text()) if args.mock_config else {})))
    subprocess.run([str(ROOT / "sim_env/scripts/build.sh"), "--ensure"], check=True)
    torch.set_num_threads(1)
    env = GateEnv(
        course,
        truth_steps=getattr(args, "truth_steps", 0),
        airframe=settings["airframe"], betaflight=settings["betaflight"],
        laps=args.laps, max_seconds=args.seconds,
        max_steps=args.max_steps,
        mock_config=config,
    )
    try:
        args.settings = settings
        train(env, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
