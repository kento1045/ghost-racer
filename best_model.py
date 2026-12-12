"""Print the checkpoint with the highest logged training episode reward."""
import argparse
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        parser.exit(1, "TensorBoard is required to read training logs.\n")

    log_dir = args.logs_dir / (args.model_dir.name + "_0")
    if not log_dir.is_dir():
        parser.error(f"No training logs at {log_dir}")
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    events.Reload()
    tag = "rollout/ep_rew_mean"
    if tag not in events.Tags()["scalars"]:
        parser.error(f"No {tag} in {log_dir}")
    scores = {event.step: event.value for event in events.Scalars(tag)}
    candidates = []
    for path in args.model_dir.glob("*.zip"):
        if path.stem.isdecimal():
            score = scores.get(int(path.stem), math.nan)
            if math.isfinite(score):
                candidates.append((score, int(path.stem), path))
    if not candidates:
        parser.error("No checkpoint matches a logged reward step.")
    score, step, path = max(candidates)
    print(f"{tag}={score:.4f} at step {step}", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
