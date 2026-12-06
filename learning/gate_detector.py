"""Train a pixel classifier from Gazebo gate geometry and evaluate on a second course."""
import argparse
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from ghost_racer.pose_estimation.gate_detection import GateDetector, color_bins
from ghost_racer.pose_estimation.pnp import camera_in_world, match_pose
from learning.config import DEFAULT_PROFILE, load_config
from sim_env.circuit import launch, load_course
from sim_env.client import ROOT, Simulator
from sim_env.race import state_from_truth
from sim_env.vision import FOCAL, HEIGHT, K, WIDTH, corners, opening_unoccluded, project, rail_boxes


def teacher(course, state, tilt, shifts):
    """Intersect camera rays with the same rail boxes used by the world builder.

    Ray depth also identifies corners hidden behind nearer rails. Work in image
    tiles implicitly by restricting intersection tests to each box projection.
    """
    origin, axes = camera_in_world(state, tilt)
    yy, xx = np.indices((HEIGHT, WIDTH))
    rays = (
        np.stack(
            ((xx - shifts[:, None] - K[0, 2]) / FOCAL, (yy - K[1, 2]) / FOCAL, np.ones_like(xx)), axis=-1
        )
        @ axes.T
    )
    nearest = np.full((HEIGHT, WIDTH), np.inf)
    gate_corners = []
    for gate in course["gates"]:
        for center, basis, half in rail_boxes(gate):
            vertices = center + (np.array(list(product([-1, 1], repeat=3))) * half) @ basis.T
            uv, z = project(vertices, origin, axes)
            if z.max() < 0.025:
                continue
            x0, y0, x1, y1 = 0, 0, WIDTH, HEIGHT
            if z.min() > 0.025:
                margin = abs(shifts).max() + 2
                x0, y0 = np.maximum(0, np.floor(uv.min(axis=0) - margin)).astype(int)
                x1, y1 = np.minimum([WIDTH, HEIGHT], np.ceil(uv.max(axis=0) + margin)).astype(int)
            if x1 <= x0 or y1 <= y0:
                continue
            direction = rays[y0:y1, x0:x1] @ basis
            direction = np.where(abs(direction) < 1e-12, 1e-12, direction)
            relative = (center - origin) @ basis
            a, b = (relative - half) / direction, (relative + half) / direction
            enter = np.maximum(0.025, np.minimum(a, b).max(axis=2))
            leave = np.maximum(a, b).min(axis=2)
            tile = nearest[y0:y1, x0:x1]
            np.minimum(tile, np.where(leave >= enter, enter, np.inf), out=tile)
        points = corners(gate)
        gate_corners.append((*project(points, origin, axes), opening_unoccluded(points, origin, course)))

    labels = []
    for uv, depth, visible in gate_corners:
        rows = np.clip(np.rint(uv[:, 1]), 0, HEIGHT - 1).astype(int)
        uv[:, 0] += shifts[rows]
        inside = (
            (depth > 0.025)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < WIDTH - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < HEIGHT - 1)
        )
        if inside.all() and visible and np.ptp(uv, axis=0).min() >= 12:
            labels.append(uv)
    return np.isfinite(nearest), labels


def collect(config, course, episodes, seed, noise):
    rng = np.random.default_rng(seed)
    airframe = config.settings.airframe.simulator_parameters()
    tilt = airframe["camera_tilt_deg"]
    sim = Simulator()
    sticks = np.array([0.0, 0.0, 0.0, 0.35])
    try:
        for episode in range(episodes):
            _, initial = launch(course, rng)
            # Include near-level views as well as approach angles at racing pitch.
            initial["pose"][4] += np.deg2rad(tilt) * rng.uniform(0, 1)
            if episode % 4 == 3:
                initial["pose"][5] += np.pi
            sim.reset(
                course=course,
                seed=int(rng.integers(2**32)),
                launch=initial,
                action=sticks.tolist(),
                randomize=False,
                camera=True,
                labels=True,
                noise=noise,
                airframe=airframe,
                betaflight=asdict(config.settings.betaflight),
            )
            frames = 0
            for _ in range(25):
                for frame in sim.step(sticks)["frames"]:
                    state = state_from_truth(frame["pose"])
                    mask, labels = teacher(course, state, tilt, np.array(frame["shifts"]))
                    yield frame["rgb"], mask, labels, state
                    frames += 1
            if not frames:
                raise RuntimeError(f"No training images in episode {episode}")
    finally:
        sim.close()


def fit(samples):
    counts = np.zeros((2, 180 * 32), dtype=float)
    frames = 0
    for rgb, mask, _, _ in samples:
        bins = color_bins(rgb)
        # Exclude mixed edge pixels from both classes.
        for label in [0, 1]:
            interior = cv2.erode((mask == label).astype(np.uint8), np.ones((3, 3), np.uint8))
            counts[label] += np.bincount(bins[interior != 0], minlength=counts.shape[1])
        frames += 1
    if counts.sum(axis=1).min() == 0:
        raise ValueError("Training needs visible rails and background")
    print(f"Training frames: {frames}", flush=True)
    return ((counts[1] + 1) / (counts.sum(axis=0) + 3)).astype(np.float32)


def evaluate(samples, detectors, course, tilt):
    stats = {
        name: dict(frames=0, matched=0, missed=0, extra=0, corner_px=[], position_m=[]) for name in detectors
    }
    for rgb, _, labels, truth in samples:
        prior = replace(truth, position=truth.position + [0.05, -0.05, 0.03])
        for name, detector in detectors.items():
            stat = stats[name]
            stat["frames"] += 1
            detections = detector.detect(rgb)
            pairs = []
            for i, d in enumerate(detections):
                for j, label in enumerate(labels):
                    distances = [
                        np.linalg.norm(np.roll(p, k, axis=0) - label, axis=1).mean()
                        for p in (d.corners, d.corners[::-1])
                        for k in range(4)
                    ]
                    if min(distances) <= 5:
                        pairs.append((min(distances), i, j))
            used, matched = set(), set()
            for error, i, j in sorted(pairs):
                if i not in used and j not in matched:
                    used.add(i)
                    matched.add(j)
                    stat["corner_px"].append(error)
            stat["matched"] += len(matched)
            stat["missed"] += len(labels) - len(matched)
            stat["extra"] += len(detections) - len(used)
            pose = match_pose(detections, course, prior, tilt)
            if pose is not None:
                stat["position_m"].append(float(np.linalg.norm(pose[0] - truth.position)))
    for stat in stats.values():
        for key in ("corner_px", "position_m"):
            values = stat.pop(key)
            stat["mean_" + key] = float(np.mean(values)) if values else None
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--validation-course", type=Path, default=ROOT / "sim_env/layouts/chicane.json")
    parser.add_argument("--episodes", type=int, default=8, help="Training episodes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gate_detector.npy")
    args = parser.parse_args()
    config = load_config(args.config)
    course, validation = load_course(config.course), load_course(args.validation_course)
    if course == validation or args.episodes < 1 or not 0 <= args.noise <= 1:
        parser.error("Use distinct courses, positive episode count and noise in [0,1]")
    table = fit(collect(config, course, args.episodes, args.seed, args.noise))
    learned = GateDetector()
    learned.table = table
    stats = evaluate(
        collect(config, validation, max(2, args.episodes // 4), args.seed + 1, args.noise),
        {"baseline": GateDetector(), "learned": learned},
        validation,
        config.settings.airframe.camera_tilt_deg,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        np.save(tmp, table)
    Path(tmp.name).replace(args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
