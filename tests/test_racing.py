"""Contracts at the EKF, policy and simulator boundaries."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import io
import json
import os
import struct
import subprocess
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from ghost_racer.model import Actor, HIDDEN, command, observation
from ghost_racer.pose_estimation.ekf import EKF, EKFConfig, EKFEstimator, EKFState, MockEKFConfig
from learning.env import GateEnv, estimator_gate, state_from_truth
from sim_env.circuit import crossing, gate_axes, launch, load_course, touches_gate
from sim_env.client import Simulator
from sim_env.race import perception_penalty
from sim_env.sitl import EpisodeNoise, MOTORS, channels


class TrainingTests(unittest.TestCase):
    def test_ppo_starts_without_synthetic_observations(self):
        from learning.config import TrainingConfig
        from learning.train import train

        config = TrainingConfig(steps=128, rollout_steps=128)
        with patch("learning.train.make_training_env") as make_env, \
                patch("learning.train.PPO") as ppo, \
                patch("learning.train.save_training") as save:
            normalized = make_env.return_value
            model = ppo.return_value
            train({}, config, Path("unused"), None)
            normalized.obs_rms.update.assert_not_called()
            normalized.normalize_obs.assert_not_called()
            model.learn.assert_called_once_with(total_timesteps=128, callback=None)
            save.assert_called_once_with(model, normalized, config, Path("unused"))
            normalized.close.assert_called_once_with()


class SimulatorTests(unittest.TestCase):
    def test_resets_share_one_process_and_close_releases_it(self):
        with patch("sim_env.client.subprocess.Popen") as popen, \
                patch("sim_env.client.select.select", return_value=([True], [], [])):
            process = popen.return_value
            process.stdin = io.BytesIO()
            process.stdout = io.BytesIO(b'{"timestamp":1}\n{"timestamp":2}\n{"timestamp":3}\n')
            sim = Simulator()
            self.assertEqual(sim.reset(seed=1)["timestamp"], 1)
            self.assertEqual(sim.step(np.zeros(4))["timestamp"], 2)
            self.assertEqual(sim.reset(seed=2)["timestamp"], 3)
            popen.assert_called_once()
            self.assertEqual(
                [json.loads(line) for line in process.stdin.getvalue().splitlines()],
                [{"reset": {"seed": 1}}, [0, 0, 0, 0], {"reset": {"seed": 2}}],
            )
            sim.close()
            sim.close()
            process.wait.assert_called_once_with(timeout=10)
            self.assertIsNone(sim.process)

    def test_worker_exit_is_not_silently_restarted(self):
        with patch("sim_env.client.subprocess.Popen") as popen, \
                patch("sim_env.client.select.select", return_value=([True], [], [])):
            process = popen.return_value
            process.stdin, process.stdout = io.BytesIO(), io.BytesIO(b"")
            sim = Simulator()
            with self.assertRaisesRegex(RuntimeError, "exited"):
                sim.reset(seed=1)
            popen.assert_called_once()
            self.assertIsNone(sim.process)

    def test_episode_noise_reset_discards_history_and_battery_drain(self):
        packet = struct.pack("<7d", 20.0, 1, 2, 3, 4, 5, 6) + b"pose"
        motors = MOTORS.pack(200, 300, 400, 500)
        first = EpisodeNoise(7, True)
        expected = first.sensor(packet), first.motors(motors)
        for _ in range(100):
            first.sensor(packet)
            first.motors(motors)
        self.assertLess(first.battery, 1)
        reset = EpisodeNoise(7, True)
        self.assertEqual((reset.sensor(packet), reset.motors(motors)), expected)
        truth = EpisodeNoise(7, False)
        self.assertEqual((truth.sensor(packet), truth.motors(motors)), (packet, motors))

    @unittest.skipUnless(os.environ.get("GHOST_RACER_INTEGRATION") == "1",
                         "Set GHOST_RACER_INTEGRATION=1 to run Gazebo/SITL flight checks")
    def test_camera_and_host_pause_do_not_delay_motor_commands(self):
        course = load_course(Path(__file__).resolve().parents[1] / "sim_env/layouts/hairpin.json")
        trajectories = []
        for camera in (False, True):
            sim = Simulator()
            samples = []
            try:
                sim.reset(
                    course=course, seed=7, randomize=False, camera=camera, noise=0,
                    launch=dict(pose=[0, 0, 1, 0, 0, 0], velocity=[0, 0, 0], rates=[0, 0, 0]),
                    action=[0, 0, 0, .55], delays_ms={"sticks": 4},
                )
                for step in range(100):
                    if camera and step == 30:
                        sleep(1)
                    sample = sim.step(np.array([0, .1 if 30 <= step < 60 else 0, 0, .55]))
                    self.assertTrue(sample["armed"])
                    samples.append(sample["position"] + sample["rates"])
            finally:
                sim.close()
            trajectory = np.array(samples)
            self.assertGreater(trajectory[:, 2].min(), .8)
            self.assertGreater(trajectory[39, 4], .3)
            self.assertLess(abs(trajectory[-1, 4]), .05)
            trajectories.append(trajectory)
        difference = np.abs(trajectories[1] - trajectories[0])
        self.assertLess(difference[:, :3].max(), .03)
        self.assertLess(difference[:, 3:].max(), .1)

    @unittest.skipUnless(os.environ.get("GHOST_RACER_INTEGRATION") == "1",
                         "Set GHOST_RACER_INTEGRATION=1 to run Gazebo/SITL reset checks")
    def test_native_resets_keep_processes_and_clear_flight_state(self):
        course = load_course()
        _, initial = launch(course, np.random.default_rng(7))
        sim = Simulator()
        references, durations = {}, []
        identity = None
        try:
            for index in range(8):
                randomize = index % 3 == 1
                started = monotonic()
                sample = sim.reset(course=course, seed=7, randomize=randomize,
                                   launch=initial, action=[0, 0, 0, .35])
                durations.append(monotonic() - started)
                processes = subprocess.check_output(
                    ["docker", "top", sim.name, "-eo", "pid,comm"], text=True
                )
                if identity is None:
                    identity = processes
                self.assertEqual(processes, identity)
                vector = np.concatenate([sample[key] for key in
                                         ("position", "velocity", "orientation", "rates")])
                if randomize in references:
                    np.testing.assert_allclose(vector, references[randomize], atol=1e-5, rtol=0)
                references[randomize] = vector
                self.assertTrue(sample["armed"])
                last_time = sample["timestamp"]
                for _ in range(100):
                    # Alternate floor impacts and tumbling flights before resetting.
                    action = [.8, -.8, .8, .8] if index % 2 else [0, 0, 0, 0]
                    sample = sim.step(np.array(action))
                    self.assertGreater(sample["timestamp"], last_time)
                    last_time = sample["timestamp"]
            self.assertFalse(np.allclose(references[False], references[True], atol=1e-5))
            self.assertLess(np.median(durations[1:]), durations[0])
            print(f"\nReset seconds: cold={durations[0]:.3f}, warm median={np.median(durations[1:]):.3f}")
        finally:
            sim.close()


class EstimatorTests(unittest.TestCase):
    def test_zero_gate_plane_is_not_accepted_as_a_visual_observation(self):
        ekf = EKFEstimator(EKFConfig())
        ekf.reset(EKFState())
        with self.assertRaisesRegex(ValueError, "unit plane normals"):
            ekf.update_gate_lines([[1, 0, 0]], [[0, 0, 0]], [0, 0, 0], [.01], 0)

    def test_camera_prior_uses_exposure_time_between_imu_samples(self):
        ekf, reference = [EKFEstimator(EKFConfig()) for _ in range(2)]
        for estimator in (ekf, reference):
            estimator.reset(EKFState(is_valid=True))
        acceleration, gyro = [1, 0, -9.80665], [0, 0, 4]
        ekf.update_imu(acceleration, gyro, .02)
        ekf.update_pnp([.001, -.002, 0], None, np.eye(3) * .01, .005)
        reference.update_imu(acceleration, gyro, .005)
        reference.update_pnp([.001, -.002, 0], None, np.eye(3) * .01, .005)
        reference.update_imu(acceleration, gyro, .013)
        prior, expected = ekf.state_at(.013), reference.get_state()
        self.assertEqual(prior.timestamp, .013)
        for field in ("position", "velocity", "orientation", "covariance"):
            np.testing.assert_allclose(getattr(prior, field), getattr(expected, field), atol=1e-12)
        self.assertEqual(ekf.get_state().timestamp, .02)
        self.assertIsNone(ekf.state_at(.021))

    def test_delayed_camera_matches_chronological_updates(self):
        filters = [EKF(), EKF()]
        for ekf in filters:
            ekf.reset(EKFState(is_valid=True))
        imu = ([0.1, -0.2, -9.80665], [0.03, 0.05, -0.02])

        def observe(ekf, t):
            self.assertTrue(
                ekf.update_pnp([0.01, -0.005, 0.015], [-1, 0, 0, 0], 0.005 * np.eye(7), t)
            )

        for i in range(1, 21):
            t = i * 0.01
            for ekf in filters:
                ekf.update_imu(*imu, t)
            if i == 10:
                observe(filters[0], 0.095)
            if i == 14:
                for ekf in filters:
                    observe(ekf, 0.14)
        observe(filters[1], 0.095)
        first, last = [ekf.get_state() for ekf in filters]
        np.testing.assert_allclose(first.covariance, last.covariance)
        np.testing.assert_allclose(first.position, last.position)
        np.testing.assert_allclose(first.angular_velocity, imu[1] - first.angular_velocity_bias)
        self.assertAlmostEqual(np.linalg.norm(first.orientation), 1.0)
        np.testing.assert_allclose(first.orientation @ first.covariance[6:10], 0.0, atol=1e-14)
        self.assertGreaterEqual(np.linalg.eigvalsh(first.covariance).min(), -1e-14)
        self.assertTrue(first.is_valid)
        self.assertFalse(
            filters[0].update_pnp([100.0, 50.0, -10.0], None, 0.001 * np.eye(3), 0.085)
        )
        np.testing.assert_array_equal(filters[0].get_state().covariance, first.covariance)

    def test_gravity_biases_timestamps_and_validity(self):
        ekf = EKF(EKFConfig(max_visual_age=0.03, history_seconds=0.03))
        initial = EKFState(
            acceleration_bias=np.array([0.03, 0.02, 0.1]),
            angular_velocity_bias=np.array([0.04, 0.01, 0.01]),
            is_valid=True,
        )
        ekf.reset(initial)
        for i in range(1, 7):
            ekf.update_imu(
                initial.acceleration_bias + [0, 0, -9.80665],
                initial.angular_velocity_bias,
                i * 0.01,
            )
        state = ekf.get_state()
        np.testing.assert_allclose([state.velocity, state.position, state.angular_velocity], 0.0)
        self.assertFalse(state.is_valid)
        self.assertEqual(state.covariance.shape, (16, 16))
        self.assertFalse(ekf.update_pnp([0, 0, 0], None, np.eye(3), 0.01))
        self.assertFalse(ekf.update_pnp([0, 0, 0], None, np.eye(3), 0.09))
        with self.assertRaises(ValueError):
            ekf.update_imu([0, 0, 0], [0, 0, 0], state.timestamp)

    def test_mock_delay_dropout_and_repeatability(self):
        cfg = MockEKFConfig(imu_hz=50, output_delay=0.04, max_visual_age=0.04, detection_probability=0.0)
        ekf = EKF(mock=True, mock_config=cfg)
        results = []
        for _ in range(2):
            ekf.reset(EKFState(is_valid=True), seed=42)
            for i in range(1, 7):
                ekf.update_ground_truth(
                    [i * 0.02, 0, 0], [1, 0, 0], [1, 0, 0, 0], [0, 0, 0], i * 0.02
                )
            state = ekf.get_state()
            self.assertAlmostEqual(state.timestamp, 0.08)
            self.assertFalse(state.is_valid)
            self.assertAlmostEqual(np.linalg.norm(state.orientation), 1.0)
            results.append(state.position)
        np.testing.assert_array_equal(*results)


class Replay:
    """Return prescribed Gazebo ground truth without starting a container."""

    def reset(self, **episode):
        self.sample = dict(
            position=episode["launch"]["pose"][:3],
            velocity=[0, 0, 0],
            orientation=[1, 0, 0, 0],
            rates=[0, 0, 0],
            armed=True,
            timestamp=0.0,
        )
        return self.sample.copy()

    def step(self, action):
        self.sample["timestamp"] += 0.02
        return dict(self.sample, positions=[self.sample["position"]])

    def close(self):
        pass


class RaceTests(unittest.TestCase):
    def test_evaluation_records_the_input_and_outgoing_action(self):
        from learning.evaluate import fly, save_json
        from sim_env.race import RaceEnv

        env = RaceEnv(load_course(), Replay(), max_steps=2)
        records = []
        for source in ("truth", "mock"):
            calls = []

            def actor(obs):
                action = torch.cat([obs[:3].tanh(), torch.tensor([.35])])
                calls.append((obs.tolist(), action.tolist()))
                return action

            record = fly(env, actor, 7, source)
            with TemporaryDirectory() as directory:
                path = Path(directory) / "replay.json"
                save_json(path, record)
                record = json.loads(path.read_text())
            records.append(record)
            self.assertEqual(record["result"]["reason"], "step_limit")
            self.assertEqual([f["t"] for f in record["frames"]], [0., .02, .04])
            self.assertEqual(len(calls), 2)
            for frame, (inputs, outputs) in zip(record["frames"][:-1], calls):
                self.assertEqual(len(frame["observation"]), 20)
                self.assertEqual(frame["observation"], inputs)
                self.assertEqual(frame["action"], outputs)
            self.assertEqual(record["frames"][1]["observation"][-4:], calls[0][1])
            self.assertIsNone(record["frames"][-1]["observation"])
            self.assertIsNone(record["frames"][-1]["action"])
        truth, mock = records
        a, b = truth["frames"][0], mock["frames"][0]
        np.testing.assert_allclose(a["truth"], b["truth"])
        np.testing.assert_allclose(a["estimate"], a["truth"])
        self.assertFalse(np.allclose(b["estimate"], b["truth"]))
        self.assertLess(mock["frames"][-1]["measured"], mock["frames"][-1]["t"])

    def test_cli_and_web_share_training_entry_point(self):
        from learning.__main__ import main
        from learning.train import run_training
        from web.jobs import Jobs

        from learning.config import TrainingConfig, save_config

        with TemporaryDirectory() as directory:
            jobs = Jobs(Path(directory) / "runs")
            path = jobs.profile_path("test.json")
            config = TrainingConfig(steps=128, rollout_steps=128, replays=jobs.output / "replays")
            save_config(path, config)
            function, selected, options = jobs.job_config(dict(mode="train", config=path.name))
            self.assertIs(function, run_training)
            self.assertEqual(selected.steps, 128)
            self.assertEqual(options, {})
            with patch("learning.__main__.run_training") as train:
                main(["train", "--config", str(path)])
            train.assert_called_once_with(path, on_progress=None)

    def test_portal_evaluates_selected_actor_and_seed_range(self):
        from web.jobs import Jobs

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models" / "candidate" / "actor.pt"
            model.parent.mkdir(parents=True)
            model.touch()
            jobs = Jobs(root)
            request = dict(mode="evaluate", course="hairpin", model="models/candidate/actor.pt",
                           source="truth", seed=13, count=4)
            with self.assertRaises(ValueError):
                jobs.start(dict(request, model="../actor.pt"))
            from learning.evaluate import evaluate
            function, config, options = jobs.job_config(request)
            self.assertIs(function, evaluate)
            self.assertEqual((config.episodes, config.seed, config.replays), (4, 13, root / "replays"))
            self.assertEqual(options, dict(actor_path=model, source="truth"))

    def test_report_compares_only_matching_conditions_and_another_actor(self):
        from learning.evaluate import summarize
        from web.jobs import Jobs

        results = [
            dict(gates_passed=0, reason="collision", reward=-5),
            dict(gates_passed=2, reason="time_limit", reward=7),
            dict(gates_passed=8, reason="finished", reward=40),
        ]
        summary = summarize(results)
        self.assertEqual((summary["first_gate"], summary["finished"]), (2, 1))
        self.assertAlmostEqual(summary["mean_gates"], 10 / 3)
        self.assertEqual(summary["reasons"], {"collision": 1, "time_limit": 1, "finished": 1})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = Jobs(root)
            path = root / "current.json"
            doc = dict(actor="current", conditions={"seed": 7, "source": "mock"}, summary=summary)
            path.write_text(json.dumps(doc))
            (root / "z.json").write_text(
                json.dumps(dict(doc, actor="different", conditions={"seed": 8, "source": "mock"}))
            )
            (root / "y.json").write_text(json.dumps(doc))
            self.assertNotIn("comparison", jobs.report(path))
            (root / "a.json").write_text(json.dumps(dict(doc, actor="comparable")))
            self.assertEqual(jobs.report(path)["comparison"]["actor"], "comparable")

    def test_one_lap_from_random_gate_and_reset_boundary(self):
        course = load_course()
        for truth_steps in (0, 2048):
            sim = Replay()
            env = GateEnv(course, sim, truth_steps=truth_steps)
            obs, info = env.reset(seed=4)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertGreater(info["target"], 0)
            for i in range(len(course["gates"])):
                gate = course["gates"][env.target]
                normal, _ = gate_axes(gate)
                env.sample["position"] = gate["center"] - 0.1 * normal
                sim.sample["position"] = gate["center"] + 0.1 * normal
                action = np.array([0.1, 0.15, -0.2, 0.3], dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                np.testing.assert_array_equal(obs[-4:], env.action)
                expected = 5.0 - 0.02 * 0.1
                if i == 0:
                    change = env.action - np.array([0, 0, 0, 0.35])
                    expected -= 0.03 * np.sum(change**2)
                if i == len(course["gates"]) - 1:
                    expected += 15.0
                self.assertAlmostEqual(reward, expected)
                self.assertEqual(info["gates_passed"], i + 1)
                self.assertFalse(truncated)
                self.assertEqual(terminated, i + 1 == len(course["gates"]))
            self.assertEqual(info["reason"], "finished")
            with self.assertRaises(gym.error.ResetNeeded):
                env.step(action)

    def test_visibility_threshold_with_offset_camera(self):
        sample = dict(position=[0, 0, 1], orientation=[1, 0, 0, 0],
                      velocity=[0, 0, 0], rates=[0, 0, 0], timestamp=0)
        camera = MockEKFConfig(camera_position_body=(0.2, 0, 0))
        for degrees in (59.9, 60.0, 60.1):
            angle = np.deg2rad(degrees)
            center = [0.2 + np.cos(angle), np.sin(angle), 1]
            gate = estimator_gate(dict(center=center, yaw_deg=0))
            penalty = perception_penalty(sample, gate, camera, 0.1)
            expected = 0.1 * angle if degrees > 60 else 0.0
            self.assertAlmostEqual(penalty, expected)

    def test_visibility_on_crossing_scores_original_gate(self):
        course = load_course()
        sim = Replay()
        env = GateEnv(course, sim, lambda_perc=0.2, airframe={"camera_tilt_deg": 40})
        env.reset(seed=1)
        env.target = 0
        center = np.array(course["gates"][0]["center"])
        env.sample["position"] = center - [0.1, 0, 0]
        sim.sample["position"] = center + [0.1, 0, 0]
        _, reward, _, _, info = env.step(env.action)
        self.assertEqual(info["target"], 1)
        # After crossing, the old gate is behind the upward-tilted camera.
        self.assertAlmostEqual(reward, 5 - 0.02 * 0.1 - 0.2 * np.deg2rad(140))

    def test_rotated_gate_clearance_direction_and_contacts(self):
        gate = dict(center=[0.0, 0.0, 1.0], opening=[1.0, 0.8], yaw_deg=90.0)
        normal, left = gate_axes(gate)
        center = np.array(gate["center"])
        self.assertAlmostEqual(crossing(center - normal, center + normal, gate), 0.0)
        self.assertIsNone(crossing(center + normal, center - normal, gate))
        self.assertIsNone(
            crossing(center - normal + 0.5 * left, center + normal + 0.5 * left, gate)
        )
        self.assertTrue(touches_gate(center + 0.52 * left, gate))
        self.assertFalse(touches_gate(center, gate))
        path = [
            center - 0.2 * normal + 0.52 * left,
            center + 0.52 * left,
            center + 0.2 * normal + 0.52 * left,
        ]
        self.assertTrue(touches_gate(path, gate))

    def test_failure_and_truncation_use_truth(self):
        for key, value, reason in (
            ("armed", False, "lost_control"),
            ("position", [0, 0, 0.01], "collision"),
            ("position", [0, 0, 10], "out_of_bounds"),
            ("rates", [0, 0, 0], "step_limit"),
        ):
            with self.subTest(reason=reason):
                sim = Replay()
                env = GateEnv(load_course(), sim, truth_steps=0, max_steps=1)
                env.reset(seed=1)
                center = env.course["gates"][env.target]["center"]
                old_distance = np.linalg.norm(env.sample["position"] - np.array(center))
                sim.sample[key] = value
                new_distance = np.linalg.norm(sim.sample["position"] - np.array(center))
                _, reward, terminated, truncated, info = env.step([0, 0, 0, 0.3])
                expected = old_distance - new_distance - 0.02 * 0.1
                if reason != "step_limit":
                    expected -= 5
                self.assertAlmostEqual(reward, expected)
                self.assertEqual(info["reason"], reason)
                self.assertEqual(truncated, reason == "step_limit")
                self.assertNotEqual(terminated, truncated)

    def test_observation_frames_and_channel_order(self):
        truth = dict(
            position=[1.0, 2.0, 3.0],
            velocity=[3.0, 4.0, 5.0],
            orientation=[1.0, 0, 0, 0],
            rates=[1.0, 2.0, 3.0],
            timestamp=10.0,
        )
        state = state_from_truth(truth)
        np.testing.assert_allclose(state.position, [2, 1, -3])
        gate = estimator_gate(dict(center=[0, 0, 1], yaw_deg=0))
        following = estimator_gate(dict(center=[2, -1, 1], yaw_deg=90))
        action = [1.0, -1.0, 0.5, 0.25]
        obs = observation(state, gate, following, action)
        np.testing.assert_allclose(
            obs, [1, -2, -2, 3, -4, -5, 0, 0, 0, 1, -2, -3, 2, 1, 0, -np.pi / 2, *action], atol=1e-6
        )
        self.assertEqual(channels(action), (2000, 1000, 1250, 1750, 2000))
        with self.assertRaises(ValueError):
            command(None, replace(state, is_valid=False), gate, following, action, 10.0, 0.1)

    def test_export_matches_normalized_ppo(self):
        env = GateEnv(load_course(), Replay())
        normalized = VecNormalize(
            DummyVecEnv(
                [
                    lambda: gym.wrappers.RescaleAction(
                        env, -np.ones(4, np.float32), np.ones(4, np.float32)
                    )
                ]
            ),
            norm_reward=False,
        )
        try:
            model = PPO(
                "MlpPolicy",
                normalized,
                policy_kwargs=dict(
                    net_arch=dict(pi=list(HIDDEN), vf=list(HIDDEN)), activation_fn=torch.nn.Tanh
                ),
                seed=7,
                n_steps=8,
                batch_size=4,
            )
            normalized.reset()
            normalized.step(np.array([[0.1, 0.2, 0.3, 0.4]], np.float32))
            obs = np.random.default_rng(8).normal(size=(16, 20)).astype(np.float32)
            expected, _ = model.predict(normalized.normalize_obs(obs), deterministic=True)
            expected[:, 3] = (expected[:, 3] + 1.0) / 2
            with TemporaryDirectory() as directory:
                checkpoint = Path(directory, "actor.pt")
                torch.save(Actor.from_ppo(model.policy, normalized).state_dict(), checkpoint)
                actor = Actor.load(checkpoint)
            with torch.inference_mode():
                np.testing.assert_allclose(
                    actor(torch.from_numpy(obs)).numpy(), expected, atol=1e-6
                )
        finally:
            normalized.close()
