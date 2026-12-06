"""Evaluate a frozen actor, recording pre-normalization inputs and RPYT outputs."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from functools import partial
from io import BytesIO
import json
import subprocess
from uuid import uuid4

import torch

from ghost_racer.model import Actor
from learning.config import EvaluationConfig, RunConfig, evaluation_config
from sim_env.circuit import load_course
from sim_env.client import ROOT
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
    times = [r["elapsed"] for r in results if r["reason"] == "finished" and "elapsed" in r]
    return dict(finish_rate=sum(r["reason"] == "finished" for r in results) / n,
                mean_finish_seconds=sum(times) / len(times) if times else None, episodes=n, first_gate=sum(g > 0 for g in passed),
                finished=sum(r["reason"] == "finished" for r in results),
                mean_gates=sum(passed) / n, mean_reward=sum(r["reward"] for r in results) / n,
                reasons=dict(Counter(r["reason"] for r in results)))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def report_evaluation_step(on_progress, env, episode, step):
    on_progress(step, episode, env.passed if step else 0)


def evaluate(config: RunConfig, actor_path, source=None, on_progress=None):
    config = evaluation_config(config)
    if source is None:
        source = config.source if isinstance(config, EvaluationConfig) else "mock"
    settings = config.settings
    torch.set_num_threads(1)
    actor_bytes = actor_path.read_bytes()
    actor_id = hashlib.sha256(actor_bytes).hexdigest()
    actor = Actor.load(BytesIO(actor_bytes))
    cfg = settings.mock
    directory = config.replays or actor_path.parent / "replays"
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run([ROOT / "sim_env/scripts/build.sh", "--ensure"], check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = f"{stamp}_{uuid4().hex[:8]}"
    course = config.course.resolve().stem
    env = RaceEnv(
        load_course(config.course), airframe=settings.airframe.simulator_parameters(), betaflight=asdict(settings.betaflight),
        laps=config.laps, max_seconds=config.seconds, max_steps=config.max_steps, mock_config=cfg,
        lambda_perc=settings.reward.lambda_perc,
    )
    conditions = dict(
        airframe=env.airframe, betaflight=env.betaflight, course=course, layout=env.course,
        laps=config.laps, source=source, seed=config.seed, episodes=config.episodes,
        seconds=config.seconds, max_steps=config.max_steps,
        reward=asdict(settings.reward),
        mock=asdict(cfg) if source == "mock" else None,
    )
    if conditions["mock"] is not None:
        conditions["mock"]["camera_forward_body"] = list(env.mock_config.camera_forward_body)
    if settings.reward.lambda_perc:
        conditions["camera_position_body"] = list(cfg.camera_position_body)
    records = []
    try:
        for i in range(config.episodes):
            callback = None
            if on_progress:
                callback = partial(report_evaluation_step, on_progress, env, i + 1)
                callback(0)
            record = fly(env, actor, config.seed+i, source, callback)
            record.update(course=course, actor=actor_id, batch=batch)
            name = f"{stamp}_{course}_{source}_{config.seed+i}_{batch[-8:]}.json"
            save_json(directory / name, record)
            result = dict(episode=i+1, seed=config.seed+i, replay=name, **record["result"])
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
        return report
    finally:
        env.close()


if __name__ == "__main__":
    import sys
    from learning.__main__ import main

    main(["evaluate", *sys.argv[1:]])
