import argparse
import json
from dataclasses import replace
from pathlib import Path

from learning.config import DEFAULT_PROFILE, RunConfig, parse_config
from learning.evaluate import evaluate
from learning.train import run_training, train_and_evaluate


def print_progress(step, episode, passed):
    if episode:
        print(f"STEP {step} {episode} {passed}", flush=True)
    else:
        print(f"STEP {step} 0", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--course", type=Path)
    common.add_argument("--seed", type=int)
    common.add_argument("--laps", type=int)
    common.add_argument("--seconds", type=float)
    common.add_argument("--max-steps", type=int)
    common.add_argument("--episodes", type=int)
    common.add_argument("--mock-config", type=Path)
    common.add_argument("--settings", type=json.loads, help="JSON形式の機体・制御・学習設定")
    common.add_argument("--replays", type=Path)
    common.add_argument("--progress", action="store_true")

    training = commands.add_parser("train", parents=[common], argument_default=argparse.SUPPRESS)
    training.add_argument("--config", type=Path, help="学習設定JSONのパス")
    training.add_argument("--steps", type=int)
    training.add_argument("--truth-steps", type=int)
    training.add_argument("--rollout-steps", type=int)
    training.add_argument("--batch-size", type=int)
    training.add_argument("--output", type=Path)
    evaluation = commands.add_parser("evaluate", parents=[common])
    evaluation.add_argument("--actor", type=Path, default=Path("runs/actor.pt"))
    evaluation.add_argument("--source", choices=("truth", "mock"), default="mock")

    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    progress = print_progress if options.pop("progress", False) else None
    path = options.pop("config", None)
    if path and options:
        parser.error("--config と個別の設定は同時に指定できません")
    try:
        if command == "train" and (path or not options):
            return run_training(path or DEFAULT_PROFILE, on_progress=progress)

        mock_path = options.pop("mock_config", None)
        if command == "evaluate":
            actor = options.pop("actor")
            source = options.pop("source")
            config = parse_config(options, RunConfig)
        else:
            config = parse_config(options)
        if mock_path:
            overrides = json.loads(mock_path.read_text())
            config.settings.mock = replace(config.settings.mock, **overrides)
        if command == "train":
            return train_and_evaluate(config, progress)
        return evaluate(config, actor, source, progress)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
