"""Select a checkpoint by its performance on 50 fixed ground starts."""
import argparse
import json
from pathlib import Path
import sys

from evaluate_checkpoint import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    paths = sorted((p for p in args.model_dir.glob("*.zip") if p.stem.isdecimal()),
                   key=lambda path: int(path.stem))
    if not paths:
        parser.error("No numeric checkpoint files in the model directory.")

    scores = {}
    log = args.model_dir / "ground_evaluations.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            scores[entry["step"]] = entry["summary"]

    best = None
    for path in paths:
        step = int(path.stem)
        summary = scores.get(step)
        if summary is None:
            print(f"Evaluating {path.name} on 50 ground starts", file=sys.stderr)
            summary = evaluate(path)["summary"]
        score = (summary["first_gate_rate"], summary["mean_gates"], summary["takeoff_rate"], step)
        if best is None or score > best[0]:
            best = (score, path)
    (first_gate, gates, takeoff, _), path = best
    print(f"first_gate={first_gate:.0%}, mean_gates={gates:.2f}, takeoff={takeoff:.0%}", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
