"""Run the host controller against a Gazebo / Betaflight worker."""
import argparse
from time import monotonic
from dataclasses import asdict
import json
from pathlib import Path


def run_sim(args, log, profile, on_progress=None):
    import cv2
    import numpy as np
    from ghost_racer.model import Actor, command
    from sim_env.perception import SensorEstimator
    from ghost_racer.pose_estimation.gate_detection import GateDetector
    from ghost_racer.pose_estimation.pnp import ENU_NED
    from sim_env.circuit import crossing, launch, load_course
    from sim_env.client import Simulator
    from sim_env.race import estimator_gate, state_from_launch

    course = load_course(profile.course)
    airframe = profile.settings.airframe.simulator_parameters()
    gates = [estimator_gate(g) for g in course["gates"]]
    target, start = launch(course, np.random.default_rng(args.seed))
    detector = GateDetector(args.detector, course=course)
    actor = Actor.load(args.actor) if args.actor else None
    initial_action = np.array([0.0, 0.0, 0.0, 0.35])
    action = initial_action.copy()
    counts = dict(steps=0, frames=0, imu=0, detections=0, corrections=0, commands=0, gates=0)
    log.manifest.update(course=course, airframe=airframe, betaflight=asdict(profile.settings.betaflight), counts=counts)
    next_report = 0.0
    source = "initial" if actor else "fixed_test"
    sim = Simulator(stderr=log.stderr)
    try:
        sample = sim.reset(
            course=course,
            seed=args.seed,
            launch=start,
            action=action.tolist(),
            randomize=False,
            camera=True,
            noise=args.noise,
            airframe=airframe,
            delays_ms=dict(
                camera=args.camera_delay_ms, telemetry=args.telemetry_delay_ms, sticks=args.stick_delay_ms
            ),
            betaflight=asdict(profile.settings.betaflight),
        )
        log.manifest["start_time"] = sample["timestamp"]
        state = state_from_launch(start, sample["timestamp"])
        pipeline = SensorEstimator(course, airframe["camera_tilt_deg"], state, detector)
        previous = ENU_NED @ state.position
        if on_progress:
            on_progress("running", 0)
        for _ in range(round(args.seconds * 100)):
            sent = dict(sticks=action.tolist(), source=source, timestamp=sample["timestamp"])
            sample = sim.step(action)
            counts["steps"] += 1
            state, detections, corrections = pipeline.update(sample)
            counts["imu"] += len(sample["imu"])
            counts["detections"] += detections
            counts["corrections"] += corrections
            for frame in sample["frames"]:
                counts["frames"] += 1
                log.video.write(frame["rgb"].tobytes())
                if args.frame_output and counts["frames"] == 1:
                    if not cv2.imwrite(str(args.frame_output), frame["rgb"][:, :, ::-1]):
                        raise OSError(f"Could not write {args.frame_output}")
            current = ENU_NED @ state.position
            if state.is_valid and crossing(previous, current, course["gates"][target]) is not None:
                target = (target + 1) % len(gates)
                counts["gates"] += 1
            previous = current
            if actor:
                if state.is_valid and sample["timestamp"] - state.timestamp <= 0.15:
                    action = command(
                        actor,
                        state,
                        gates[target],
                        gates[(target + 1) % len(gates)],
                        action,
                        sample["timestamp"],
                        0.15,
                    )
                    counts["commands"] += 1
                    source = "model"
                else:
                    action = initial_action.copy()
                    source = "stale_estimate" if state.is_valid else "invalid_estimate"
            frames = [dict(sequence=f["sequence"], timestamp=f["timestamp"]) for f in sample["frames"]]
            row = dict(step=counts["steps"], timestamp=sample["timestamp"], command=sent,
                       estimate_valid=bool(state.is_valid), last_imu=pipeline.last_imu,
                       last_visual=pipeline.last_visual, frames=frames)
            log.steps.write(json.dumps(row, allow_nan=False) + "\n")
            if on_progress and monotonic() >= next_report:
                on_progress("running", counts["steps"])
                next_report = monotonic() + 0.5
        if on_progress:
            on_progress("saving", counts["steps"])
        print(json.dumps(counts))
        missing_video = args.seconds >= 1 + args.camera_delay_ms / 1000 and not counts["frames"]
        missing_imu = args.seconds >= 1 + args.telemetry_delay_ms / 1000 and not counts["imu"]
        if missing_video or missing_imu:
            raise RuntimeError("Simulator did not deliver both camera and IMU samples")
    finally:
        sim.close()


def execute_simulation(args, profile, on_event=None, output=None, prepare=False):
    from ghost_racer.recording import recording
    from sim_env.client import ROOT
    import subprocess

    delays = profile.settings.delays_ms
    for attr, default in (("camera_delay_ms", delays.camera), ("telemetry_delay_ms", delays.telemetry),
                          ("stick_delay_ms", delays.sticks)):
        if getattr(args, attr) is None:
            setattr(args, attr, default)
    with recording(args, output) as log:
        def notify(phase, step):
            if on_event:
                on_event(dict(phase=phase, step=step, run_id=log.directory.name))

        notify("preparing", 0)
        if prepare:
            scripts = ROOT / "sim_env/scripts"
            for cmd in (["sh", scripts / "ensure-docker.sh"], [scripts / "build.sh", "--ensure"]):
                subprocess.run(cmd, cwd=ROOT, stdout=log.stderr, stderr=log.stderr, check=True)
        run_sim(args, log, profile, notify)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    sim = modes.add_parser("sim")
    sim.add_argument("--config", type=Path, default=root / "configs/hairpin.json")
    sim.add_argument("--actor", type=Path, help="Exported actor.pt; omit for a fixed-stick sensor test")
    sim.add_argument("--detector", type=Path, help="Learned gate colour model (.npy)")
    sim.add_argument("--seconds", type=float, default=10)
    sim.add_argument("--noise", type=float, default=0.35)
    sim.add_argument("--camera-delay-ms", type=float)
    sim.add_argument("--telemetry-delay-ms", type=float)
    sim.add_argument("--stick-delay-ms", type=float)
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--frame-output", type=Path, help="Save the first received RGB frame")
    args = parser.parse_args()
    if args.mode == "sim":
        if not 0.01 <= args.seconds < float("inf") or not 0 <= args.noise <= 1:
            parser.error("seconds must be at least 0.01 and noise must be between 0 and 1")
        if not all(
            delay is None or 0 < delay < float("inf")
            for delay in (args.camera_delay_ms, args.telemetry_delay_ms, args.stick_delay_ms)
        ):
            parser.error("delays must be finite and positive")
        from learning.config import load_config
        execute_simulation(args, load_config(args.config))
    else:
        print("Normal mode activated")
        print("Initializing normal mode")


if __name__ == "__main__":
    if __package__ in (None, ""):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
