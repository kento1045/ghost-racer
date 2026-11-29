"""Evaluate a frozen actor, recording pre-normalization inputs and RPYT outputs."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np
import torch

from ghost_racer.model import Actor
from ghost_racer.pose_estimation.ekf import MockEKFConfig
from sim_env.circuit import DEFAULT_COURSE, load_course
from sim_env.client import ROOT
from learning.settings import resolve_settings
from sim_env.race import RaceEnv


def frame(env):
    state = env.estimate
    north, east, down = state.position
    return dict(t=env.sample["timestamp"] - env.start, truth=env.sample["position"],
                estimate=[east, north, -down], measured=state.timestamp - env.start,
                valid=state.is_valid, target=env.target, passed=env.passed,
                observation=None, action=None)


@torch.inference_mode()
def fly(env, actor, seed, source, on_step=None):
    obs, _ = env.reset(seed=seed, options={"mock": source == "mock", "randomize": False})
    frames = [frame(env)]
    score = 0.
    while True:
        frames[-1]["observation"] = obs.tolist()
        action = actor(torch.from_numpy(obs)).numpy()
        frames[-1]["action"] = action.tolist()
        obs, reward, terminated, truncated, info = env.step(action)
        if on_step:
            on_step(len(frames))
        score += reward
        frames.append(frame(env))
        if terminated or truncated:
            return dict(seed=seed, source=source, gates=env.course["gates"], frames=frames,
                        result=dict(reward=score, **info))


def summarize(results):
    n = len(results)
    passed = [r["gates_passed"] for r in results]
    return dict(episodes=n, first_gate=sum(g > 0 for g in passed),
                finished=sum(r["reason"] == "finished" for r in results),
                mean_gates=sum(passed) / n, mean_reward=sum(r["reward"] for r in results) / n,
                reasons=dict(Counter(r["reason"] for r in results)))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--course", type=Path, default=DEFAULT_COURSE)
    parser.add_argument("--actor", type=Path, default=Path("runs/actor.pt"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7, help="開始シード。各走で1増える")
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--settings", default="{}", help="JSON object with airframe, betaflight, mock and ppo settings")
    parser.add_argument("--mock-config", type=Path)
    parser.add_argument("--source", choices=("truth", "mock"), default="mock",
                        help="操縦性能は truth、推定誤差・遅延を含む性能は mock で評価")
    parser.add_argument("--replays", type=Path)
    args = parser.parse_args(argv)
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
    if min(args.episodes, args.max_steps) < 1 or args.seed < 0 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Expected positive episode limits and a nonnegative seed")
    torch.set_num_threads(1)
    actor_bytes = args.actor.read_bytes()
    actor_id = hashlib.sha256(actor_bytes).hexdigest()
    actor = Actor.load(BytesIO(actor_bytes))
    cfg = MockEKFConfig(**(settings["mock"] | (json.loads(args.mock_config.read_text()) if args.mock_config else {})))
    env = RaceEnv(load_course(args.course), airframe=settings["airframe"], betaflight=settings["betaflight"],
        laps=args.laps, max_seconds=args.seconds, max_steps=args.max_steps,
                  mock_config=cfg)
    directory = args.replays or args.actor.parent / "replays"
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run([ROOT / "sim_env/scripts/build.sh", "--ensure"], check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = f"{stamp}_{uuid4().hex[:8]}"
    course = args.course.resolve().stem
    conditions = dict(airframe=env.airframe, betaflight=env.betaflight, laps=args.laps, course=course, layout=env.course, source=args.source, seed=args.seed,
                      episodes=args.episodes, seconds=args.seconds, max_steps=args.max_steps,
                      mock={**asdict(cfg or MockEKFConfig()),
                            "camera_forward_body": list(env.mock_config.camera_forward_body)} if args.source == "mock" else None)
    records = []
    try:
        for i in range(args.episodes):
            def report_step(step):
                print(f"STEP {step} {i+1} {env.passed if step else 0}", flush=True)

            if args.progress:
                report_step(0)
            record = fly(env, actor, args.seed+i, args.source, report_step if args.progress else None)
            record.update(course=course, actor=actor_id, batch=batch)
            name = f"{stamp}_{course}_{args.source}_{args.seed+i}_{batch[-8:]}.json"
            save_json(directory / name, record)
            result = dict(episode=i+1, seed=args.seed+i, replay=name, **record["result"])
            records.append(result)
            print(json.dumps(result), flush=True)
        report = dict(batch=batch, actor=actor_id, conditions=conditions,
                      summary=summarize(records), results=records)
        reports = directory / "reports"
        reports.mkdir(exist_ok=True)
        save_json(reports / (batch + ".json"), report)
        s = report["summary"]
        print(f"初回ゲート通過 {s['first_gate']}/{s['episodes']} 走 · "
              f"平均 {s['mean_gates']:.1f}/{env.laps * len(env.gates)} 基 · 完走 {s['finished']}/{s['episodes']} 走")
        print(json.dumps(dict(summary=report["summary"], report=str(reports / (batch + ".json")))), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
