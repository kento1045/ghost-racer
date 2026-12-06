"""Gymnasium gate race, with independent truth scoring and policy observations."""
from dataclasses import replace
from math import radians

import gymnasium as gym
import numpy as np

from ghost_racer.model import ACTION_HIGH, ACTION_LOW, OBSERVATION_SIZE, observation
from ghost_racer.pose_estimation.ekf import EKF, EKFState, Gate, MockEKFConfig, camera_pose
from sim_env.circuit import RADIUS, bounds, crossing, launch, touches_gate
from sim_env.client import Simulator


def ned(vector):
    east, north, up = vector
    return np.array([north, east, -up])


def state_from_truth(sample):
    # R_enu_to_ned * R_flu_to_enu * R_frd_to_flu in Hamilton wxyz order.
    w, x, y, z = sample["orientation"]
    orientation = np.array([w + z, x + y, x - y, w - z]) / np.sqrt(2.0)
    return EKFState(
        position=ned(sample["position"]),
        velocity=ned(sample["velocity"]),
        orientation=orientation,
        angular_velocity=np.array([1.0, -1.0, -1.0]) * sample["rates"],
        timestamp=sample["timestamp"],
        is_valid=True,
    )


def state_from_launch(start, timestamp):
    roll, pitch, yaw = np.array(start["pose"][3:]) / 2
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    quat = [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
    return state_from_truth(
        dict(
            position=start["pose"][:3],
            velocity=start["velocity"],
            orientation=quat,
            rates=start["rates"],
            timestamp=timestamp,
        )
    )


def estimator_gate(gate):
    half_yaw = (np.pi / 2 - radians(gate["yaw_deg"])) / 2
    return Gate(ned(gate["center"]), [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])


def perception_penalty(sample, gate, camera, weight):
    if weight == 0:
        return 0.0
    state = state_from_truth(sample)
    origin, axis = camera_pose(state.position, state.orientation,
                               camera.camera_position_body, camera.camera_forward_body)
    direction = gate.position - origin
    distance = np.linalg.norm(direction)
    if distance < 1e-9:
        return 0.0
    cosine = np.clip(axis @ direction / distance, -1.0, 1.0)
    angle = np.arccos(cosine)
    # Include the exact 60-degree boundary despite rotation roundoff.
    if angle <= np.pi / 3 + 1e-12:
        return 0.0
    return weight * angle


def compute_reward(distance_gain, dt, rates, action_change, offset, reason, perception):
    reward = distance_gain - dt * (0.1 + 0.02 * rates**2)
    # Weights were tuned at 20 ms. Preserve penalties per second for a fixed
    # view angle and for sticks changing at a fixed rate.
    reward -= 0.03 * np.sum(action_change**2) * (0.02 / dt)
    if offset is not None:
        reward += 5.0 - offset
    if reason == "finished":
        reward += 15.0
    elif reason in ("lost_control", "out_of_bounds", "collision"):
        reward -= 5.0
    return float(reward - perception * (dt / 0.02))


class RaceEnv(gym.Env):
    def __init__(
        self,
        course,
        simulator=None,
        *,
        max_seconds=30.0,
        max_steps=3000,
        laps=1,
        airframe=None,
        betaflight=None,
        lambda_perc=0.0,
        mock_config=None,
        sensor_delays=None,
    ):
        super().__init__()
        if not np.isfinite(lambda_perc) or lambda_perc < 0:
            raise ValueError("lambda_perc must be finite and non-negative")
        self.lambda_perc = lambda_perc
        self.course = course
        self.sensor_delays = sensor_delays
        self.sensors = None
        self.sim = simulator if simulator is not None else Simulator()
        self.gates = [estimator_gate(g) for g in course["gates"]]
        self.mock_config = replace(mock_config or MockEKFConfig(), gates=self.gates)
        if type(laps) is not int or laps < 1:
            raise ValueError("laps must be a positive integer")
        self.laps = laps
        self.airframe = airframe or {}
        self.betaflight = betaflight or {}
        tilt = radians(self.airframe.get("camera_tilt_deg", 0.0))
        self.mock_config = replace(self.mock_config,
                                   camera_forward_body=(np.cos(tilt), 0.0, -np.sin(tilt)))
        self.max_seconds = max_seconds
        self.max_steps = max_steps
        self.low, self.high = bounds(course)
        self.action_space = gym.spaces.Box(ACTION_LOW, ACTION_HIGH, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), np.float32)
        self.active = False

    def _observe(self):
        if self.sensors:
            state, _, _ = self.sensors.update(self.sample)
        else:
            state = state_from_truth(self.sample)
        if self.estimator:
            self.estimator.update_ground_truth(
                state.position,
                state.velocity,
                state.orientation,
                state.angular_velocity,
                state.timestamp,
            )
            state = self.estimator.get_state()
        self.estimate = state
        target = self.gates[self.target]
        following = self.gates[(self.target + 1) % len(self.gates)]
        return observation(state, target, following, self.action)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.active = False
        self.target, initial = launch(self.course, self.np_random)
        episode_seed, mock_seed = map(int, self.np_random.integers(2**32, size=2))
        options = options or {}
        randomized = options.get("randomize", False)
        self.action = np.array([0.0, 0.0, 0.0, 0.35], dtype=np.float32)
        self.sample = self.sim.reset(
            course=self.course,
            seed=episode_seed,
            launch=initial,
            action=self.action.tolist(),
            randomize=randomized,
            airframe=self.airframe, betaflight=self.betaflight,
            **({"camera": True, "delays_ms": self.sensor_delays} if self.sensor_delays is not None else {}),
        )
        self.estimator = None
        if self.sensor_delays is not None:
            from sim_env.perception import SensorEstimator
            self.sensors = SensorEstimator(self.course, self.airframe.get("camera_tilt_deg", 0),
                                           state_from_launch(initial, self.sample["timestamp"]))
        elif options.get("mock", False):
            c = self.mock_config
            scale = self.np_random.uniform(0.8, 1.2) if randomized else 1.0
            config = replace(
                c,
                output_delay=c.output_delay * (self.np_random.uniform(0.8, 1.2) if randomized else 1.0),
                position_noise_std=c.position_noise_std * scale,
                velocity_noise_std=c.velocity_noise_std * scale,
                attitude_noise_std=c.attitude_noise_std * scale,
            )
            self.estimator = EKF(mock=True, mock_config=config)
            self.estimator.reset(state_from_truth(self.sample), seed=mock_seed)
        self.start = self.sample["timestamp"]
        self.passed = self.steps = 0
        self.active = True
        return self._observe(), {"target": self.target}

    def _flight_result(self, positions, rates, prev, pos, gate):
        if not self.sample["armed"]:
            return "lost_control", "disarmed", None
        if rates > 25.0:
            return "lost_control", "angular_rate", None
        if (positions < self.low).any() or (positions > self.high).any():
            return "out_of_bounds", None, None
        if (positions[:, 2] - self.low[2] <= RADIUS).any():
            return "collision", "floor", None
        if (self.high[2] - positions[:, 2] <= RADIUS).any():
            return "collision", "ceiling", None
        if (positions - self.low <= RADIUS).any() or (self.high - positions <= RADIUS).any():
            return "collision", "wall", None
        gates = self.course["gates"]
        if any(touches_gate(positions, g) for g in gates):
            return "collision", "gate_frame", None
        offset = crossing(prev, pos, gate)
        if offset is not None and self.passed + 1 == self.laps * len(gates):
            return "finished", None, offset
        return "flying", None, offset

    def step(self, action):
        if not self.active:
            raise gym.error.ResetNeeded("Call reset before the next step")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Invalid RPYT command")
        if self.sensors and (not self.estimate.is_valid or self.sample["timestamp"] - self.estimate.timestamp > .15):
            action = np.array([0., 0., 0., .35], dtype=np.float32)
        old = self.sample
        try:
            self.sample = self.sim.step(action)
            dt = self.sample["timestamp"] - old["timestamp"]
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError("Simulator time did not advance")
        except BaseException:
            self.close()
            raise
        pos, prev = np.array(self.sample["position"]), np.array(old["position"])
        positions = np.asarray(self.sample["positions"])
        rates = np.linalg.norm(self.sample["rates"])
        gates = self.course["gates"]
        gate = gates[self.target]
        distance_gain = np.linalg.norm(prev - gate["center"]) - np.linalg.norm(pos - gate["center"])
        reason, detail, offset = self._flight_result(positions, rates, prev, pos, gate)
        perception = perception_penalty(self.sample, self.gates[self.target], self.mock_config, self.lambda_perc)
        reward = compute_reward(distance_gain, dt, rates, action - self.action, offset, reason, perception)

        if offset is not None:
            self.passed += 1
            self.target = (self.target + 1) % len(gates)
        self.action = action.copy()
        self.steps += 1
        elapsed = self.sample["timestamp"] - self.start
        terminated = reason != "flying"
        truncated = not terminated and (elapsed >= self.max_seconds or self.steps >= self.max_steps)
        if truncated:
            reason = "time_limit" if elapsed >= self.max_seconds else "step_limit"
        self.active = not (terminated or truncated)
        info = dict(reason=reason, gates_passed=self.passed, target=self.target, elapsed=elapsed,
                    laps_completed=self.passed // len(gates), target_laps=self.laps)
        if detail:
            info["detail"] = detail
        return self._observe(), float(reward), terminated, truncated, info

    def close(self):
        self.active = False
        self.sim.close()
