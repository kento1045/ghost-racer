"""Gymnasium gate race, with independent truth scoring and policy observations."""
from dataclasses import replace
from math import radians

import gymnasium as gym
import numpy as np

from ghost_racer.model import ACTION_HIGH, ACTION_LOW, OBSERVATION_SIZE, observation
from ghost_racer.pose_estimation.ekf import EKF, EKFState, Gate, MockEKFConfig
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


def estimator_gate(gate):
    half_yaw = (np.pi / 2 - radians(gate["yaw_deg"])) / 2
    return Gate(ned(gate["center"]), [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])


class RaceEnv(gym.Env):
    def __init__(
        self,
        course,
        simulator=None,
        *,
        max_seconds=30.0,
        max_steps=1500,
        laps=1,
        airframe=None,
        betaflight=None,
        mock_config=None
    ):
        super().__init__()
        self.course = course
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
        )
        self.estimator = None
        if options.get("mock", False):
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

    def step(self, action):
        if not self.active:
            raise gym.error.ResetNeeded("Call reset before the next step")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Invalid RPYT command")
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
        reward = (
            distance_gain
            - dt * (0.1 + 0.02 * rates**2)
            - 0.03 * np.sum((action - self.action) ** 2)
        )
        self.action = action.copy()
        self.steps += 1
        elapsed = self.sample["timestamp"] - self.start
        reason = "flying"
        detail = None
        if not self.sample["armed"] or rates > 25.0:
            detail = "disarmed" if not self.sample["armed"] else "angular_rate"
            reason = "lost_control"
        elif (positions < self.low).any() or (positions > self.high).any():
            reason = "out_of_bounds"
        elif (positions - self.low <= RADIUS).any() or (self.high - positions <= RADIUS).any():
            reason = "collision"
            if (positions[:, 2] - self.low[2] <= RADIUS).any():
                detail = "floor"
            elif (self.high[2] - positions[:, 2] <= RADIUS).any():
                detail = "ceiling"
            else:
                detail = "wall"
        elif any(touches_gate(positions, g) for g in gates):
            reason, detail = "collision", "gate_frame"
        else:
            offset = crossing(prev, pos, gate)
            if offset is not None:
                reward += 5.0 - offset
                self.passed += 1
                self.target = (self.target + 1) % len(gates)
                if self.passed == self.laps * len(gates):
                    reason = "finished"
                    reward += 15.0
        terminated = reason != "flying"
        if terminated and reason != "finished":
            reward -= 5.0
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
