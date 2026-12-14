import json

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np

from sim_env.rotorpy_backend import AIR65, BatchedDroneSimulator, fraction, positive


class DroneSimulator:
    """Single-vehicle NumPy interface. Public quaternions remain WXYZ."""

    def __init__(self, model_path=AIR65, update_hz=100.0, *, device="cpu"):
        self.batch = BatchedDroneSimulator(model_path, update_hz, device=device)
        self.dt = self.batch.dt
        self.update_hz = self.batch.update_hz
        self.reset()

    @property
    def model_config(self):
        return self.batch.model_config

    @property
    def camera_tilt_deg(self):
        return self.batch.camera_tilt_deg

    @property
    def hover_throttle(self):
        return self.batch.hover_throttle

    @property
    def ground_contact_speed(self):
        return self.batch.ground_contact_speed[0].item()

    @property
    def body_accel_z(self):
        return self.batch.body_accel_z[0].item()

    def reload_model(self, path):
        """Validate a replacement before switching, preserving flight state."""
        self.batch = self.batch.with_model(path)

    def reset(self, *, position=(0, 0, 0), velocity=(0, 0, 0),
              quaternion=(1, 0, 0, 0), angular_velocity=(0, 0, 0)):
        w, x, y, z = quaternion
        self.batch.reset(x=position, v=velocity, q=[x, y, z, w], w=angular_velocity)
        self.set_control(1500, 1500, 1500, 1000)

    def set_control(self, roll, pitch, yaw, throttle):
        values = (roll, pitch, yaw, throttle)
        if not all(1000 <= value <= 2000 for value in values):
            raise ValueError("Control input must be between 1000 and 2000")
        self._control = [values]

    @staticmethod
    def _multiply_quaternions(q, r):
        """Return the Hamilton product of two scalar-first quaternions."""
        w, x, y, z = q
        a, b, c, d = r
        return np.array([
            w*a - x*b - y*c - z*d,
            w*b + x*a + y*d - z*c,
            w*c - x*d + y*a + z*b,
            w*d + x*c - y*b + z*a,
        ])

    def update(self):
        self.batch.step_rc(self._control)

    def step_action(self, action):
        self.batch.step_action(np.asarray(action)[None, :])

    def get_time(self):
        return self.batch.steps[0].item() * self.dt

    def _read(self, key):
        return self.batch.state[key][0].cpu().numpy().copy()

    def get_position(self):
        return self._read("x")

    def get_quaternion(self):
        return np.roll(self._read("q"), 1)

    def get_pose(self):
        return self.get_position(), self.get_quaternion()

    def get_velocity(self):
        return self._read("v")

    def get_angular_velocity(self):
        return self._read("w")


class RaceEnv(gym.Env):
    """PPO gate race. Course poses are in ENU, local axes are forward/left/up."""

    time_limit = 30.
    takeoff_height = 0.10

    def __init__(self, model_path, course_path, *, lambda_perc=0.0, device="cpu"):
        from ghost_racer.model import ACTION_LOW, ACTION_HIGH, OBSERVATION_SIZE
        from ghost_racer.pose_estimation.ekf import Gate, _rot

        with open(course_path, encoding="utf-8") as stream:
            course = json.load(stream)
        with open(model_path, encoding="utf-8") as stream:
            training = json.load(stream).get("TrainConfig", {})
        self.gate_bonus = float(training.get("gate_bonus", 1.0))
        self.takeoff_grace = training.get("takeoff_grace_s")
        if self.takeoff_grace is not None:
            self.takeoff_grace = positive(self.takeoff_grace, "takeoff_grace_s")
        # Defaults preserve rewards when evaluating older checkpoints.
        self.takeoff_climb_reward = float(training.get("takeoff_climb_reward", 0.0))
        self.takeoff_bonus = float(training.get("takeoff_bonus", 0.0))
        self.takeoff_failure_penalty = float(training.get("takeoff_failure_penalty", 10.0))
        self.pre_takeoff_penalty_scale = fraction(
            training.get("pre_takeoff_penalty_scale", 1.0), "pre_takeoff_penalty_scale"
        )
        self.practice_first_gate = training.get("first_gate_curriculum", False)
        self.simulator = DroneSimulator(model_path, device=device)
        self.lambda_perc = float(lambda_perc)
        if not np.isfinite(self.lambda_perc) or self.lambda_perc < 0:
            raise ValueError("lambda_perc must be finite and nonnegative")
        tilt = np.deg2rad(self.simulator.camera_tilt_deg)
        self.camera_axis = np.array([np.cos(tilt), 0., np.sin(tilt)])
        self.action_space = gym.spaces.Box(ACTION_LOW, ACTION_HIGH, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBSERVATION_SIZE,), np.float32)
        self.arena_min = np.array(course["arena"]["min"], dtype=float)
        self.arena_max = np.array(course["arena"]["max"], dtype=float)
        size = course["gate_size"]
        self.opening_half = np.array(size["opening"], dtype=float) / 2
        width, height = self.opening_half
        outer_width, outer_height = np.array(size["outer"], dtype=float) / 2
        depth = size["depth"] / 2
        if not (0 < width < outer_width and 0 < height < outer_height and depth > 0):
            raise ValueError("Invalid gate dimensions")
        # Four solid rails in gate-local coordinates, shared by all gates.
        self.rail_min = np.array([[-depth, -outer_width, -outer_height],
                                  [-depth, width, -outer_height],
                                  [-depth, -width, -outer_height],
                                  [-depth, -width, height]])
        self.rail_max = np.array([[depth, -width, outer_height],
                                  [depth, outer_width, outer_height],
                                  [depth, width, -height],
                                  [depth, width, outer_height]])
        self.gates = []
        rotations = []
        self.centers = np.array([g["center"] for g in course["gates"]], dtype=float)
        if not len(self.centers):
            raise ValueError("A course requires at least one gate")
        for center, gate in zip(self.centers, course["gates"]):
            # Intrinsic yaw, pitch (positive up), roll (right-handed about +X).
            yaw, pitch, roll = np.deg2rad([gate["yaw_deg"], gate["pitch_deg"], gate["roll_deg"]]) / 2
            q_yaw = [np.cos(yaw), 0, 0, np.sin(yaw)]
            q_pitch = [np.cos(pitch), 0, -np.sin(pitch), 0]
            q_roll = [np.cos(roll), np.sin(roll), 0, 0]
            q = DroneSimulator._multiply_quaternions(q_yaw, q_pitch)
            q = DroneSimulator._multiply_quaternions(q, q_roll)
            rotations.append(_rot(q))
            self.gates.append(Gate(self._ned(center), self._ned_attitude(q)))
        self.rotations = np.array(rotations)

    def gate_corners(self, index):
        """Inner opening corners in ENU, TL/TR/BR/BL as seen from the front."""
        w, h = self.opening_half
        local = np.array([[0, w, h], [0, -w, h], [0, -w, -h], [0, w, -h]])
        return self.centers[index] + local @ self.rotations[index].T

    @staticmethod
    def _ned_attitude(q):
        """Convert ENU/FLU attitude to NED/FRD."""
        w, x, y, z = q
        return np.array([w + z, x + y, x - y, w - z]) / np.sqrt(2)

    @staticmethod
    def _ned(enu):
        return np.array([enu[1], enu[0], -enu[2]])

    def _observation(self):
        from ghost_racer.model import observation
        from ghost_racer.pose_estimation.ekf import EKFState

        sim = self.simulator
        attitude = self._ned_attitude(sim.get_quaternion())
        state = EKFState(position=self._ned(sim.get_position()),
                         velocity=self._ned(sim.get_velocity()), orientation=attitude,
                         angular_velocity=sim.get_angular_velocity() * [1, -1, -1])
        following = (self.target + 1) % len(self.gates)
        return observation(state, self.gates[self.target], self.gates[following], self.previous_action)

    def practice_start(self, rng):
        forward, left, up = self.rotations[0].T
        for _ in range(1000):
            pos = (self.centers[0] - forward * rng.uniform(0.35, 0.75)
                   + left * rng.uniform(-0.12, 0.12) + up * rng.uniform(-0.10, 0.10))
            if (pos[2] >= self.takeoff_height and np.all(pos >= self.arena_min)
                    and np.all(pos <= self.arena_max) and not self._hits_frame(pos, pos)):
                yaw = np.arctan2(forward[1], forward[0]) + rng.uniform(-0.25, 0.25)
                return dict(position=pos, velocity=forward * rng.uniform(0.3, 0.7),
                            quaternion=[np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
        raise ValueError("No valid airborne practice start near the first gate")

    def reset(self, *, seed=None, options=None):
        """Pass initial_state (DroneSimulator.reset kwargs) and target for evaluation."""
        super().reset(seed=seed)
        options = options or {}
        self.target = options.get("target", 0)
        if not isinstance(self.target, (int, np.integer)) or not 0 <= self.target < len(self.gates):
            raise ValueError("Invalid target gate index")
        if "initial_state" in options:
            self.simulator.reset(**options["initial_state"])
        elif self.practice_first_gate and self.target == 0:
            self.simulator.reset(**self.practice_start(self.np_random))
        else:
            rng = self.np_random
            normal = self.rotations[self.target, :, 0]
            launch = self.centers[self.target] - normal * rng.uniform(0.7, 1.3)
            launch += self.rotations[self.target, :, 1] * rng.uniform(-0.3, 0.3)
            launch[2] = 0.
            if (rng.random() < 0.5 and (launch - self.centers[self.target]) @ normal < 0
                    and np.all(launch >= self.arena_min) and np.all(launch <= self.arena_max)
                    and not self._hits_frame(launch, launch)):
                pos = launch
                yaw = np.arctan2(normal[1], normal[0]) + rng.uniform(-np.pi/4, np.pi/4)
                velocity = rates = np.zeros(3)
            else:
                for _ in range(1000):
                    pos = rng.uniform(self.arena_min, self.arena_max)
                    if not self._hits_frame(pos, pos):
                        break
                else:
                    raise ValueError("Could not find an open launch position in the arena")
                if "target" not in options:
                    delta = self.centers - pos
                    ahead = np.sum(delta * self.rotations[:, :, 0], axis=1) > 0
                    distances = np.linalg.norm(delta, axis=1)
                    self.target = int(np.argmin(np.where(ahead, distances, np.inf) if ahead.any() else distances))
                yaw = rng.uniform(-np.pi, np.pi)
                velocity = rng.uniform(-0.5, 0.5, 3)
                rates = rng.uniform(-0.1, 0.1, 3)
            self.simulator.reset(position=pos, velocity=velocity, angular_velocity=rates,
                                 quaternion=[np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
        self.ground_start = self.simulator.get_position()[2] == 0.
        self.took_off = False
        self.takeoff_peak = 0.
        self.previous_action = np.array([0, 0, 0, -1], dtype=np.float32)
        return self._observation(), {}

    def _hits_frame(self, start, end):
        """Clip the swept point segment against each solid rail's three slabs."""
        world_to_gate = self.rotations.transpose(0, 2, 1)
        # Each (gate, 1, xyz) segment is tested against all four local rail boxes.
        origin = np.einsum("gij,gj->gi", world_to_gate, start - self.centers)[:, None, :]
        delta = (world_to_gate @ (end - start))[:, None, :]
        moving = delta != 0
        divisor = np.where(moving, delta, 1.)
        a = (self.rail_min - origin) / divisor
        b = (self.rail_max - origin) / divisor
        enter = np.maximum(np.where(moving, np.minimum(a, b), -np.inf).max(axis=-1), 0.)
        leave = np.minimum(np.where(moving, np.maximum(a, b), np.inf).min(axis=-1), 1.)
        outside = (~moving & ((origin < self.rail_min) | (origin > self.rail_max))).any(axis=-1)
        return bool(np.any(~outside & (enter <= leave)))

    def _camera_penalty(self, position):
        from ghost_racer.pose_estimation.ekf import _rot

        direction = self.centers[self.target] - position
        distance = np.linalg.norm(direction)
        if self.lambda_perc == 0 or distance == 0:
            return 0.
        optical_axis = _rot(self.simulator.get_quaternion()) @ self.camera_axis
        cosine = np.clip(optical_axis @ direction / distance, -1., 1.)
        if cosine >= 0.5 - 1e-14:  # within 60 degrees, including its boundary
            return 0.
        return self.lambda_perc * np.arccos(cosine)

    def _update_takeoff(self, height):
        """Reward only new height records up to the first takeoff."""
        if not self.ground_start or self.took_off or height <= self.takeoff_peak:
            return 0.
        peak = min(height, self.takeoff_height)
        reward = self.takeoff_climb_reward * (peak - self.takeoff_peak) / self.takeoff_height
        self.takeoff_peak = peak
        if height >= self.takeoff_height:
            self.took_off = True
            reward += self.takeoff_bonus
        return reward

    def step(self, action):
        action = np.asarray(action)
        if (action.shape != (4,) or not np.isfinite(action).all()
                or np.any(action < -1) or np.any(action > 1)):
            raise ValueError("Expected four finite stick commands in [-1, 1]")
        sim = self.simulator
        start = sim.get_position()
        self.previous_action = action.astype(np.float32)
        sim.step_action(self.previous_action)
        end = sim.get_position()

        center = self.centers[self.target]
        world_to_gate = self.rotations[self.target].T
        before = world_to_gate @ (start - center)
        after = world_to_gate @ (end - center)
        passed = False
        if before[0] < 0 <= after[0]:
            fraction = -before[0] / (after[0] - before[0])
            crossing = before[1:] + fraction * (after[1:] - before[1:])
            passed = bool(np.all(np.abs(crossing) < self.opening_half))
        reason = None
        if self._hits_frame(start, end):
            reason = "gate_collision"
        elif sim.ground_contact_speed > 2.:
            reason = "ground_collision"
        elif np.any(end < self.arena_min) or np.any(end > self.arena_max):
            reason = "out_of_bounds"
        takeoff_reward = self._update_takeoff(end[2])
        if reason is None and self.takeoff_grace is not None and sim.get_time() >= self.takeoff_grace:
            if self.ground_start and not self.took_off:
                reason = "takeoff_failure"
            elif end[2] <= 0:
                reason = "ground_collision"
        terminated = reason is not None
        gate_distance = None
        camera_penalty = 0.
        if terminated:
            reward = -self.takeoff_failure_penalty if reason == "takeoff_failure" else -10.
            passed = False
        elif passed:
            gate_distance = float(np.linalg.norm(after))
            reward = self.gate_bonus - gate_distance / self.opening_half[0]
            self.target = (self.target + 1) % len(self.gates)
        else:
            progress = np.linalg.norm(before) - np.linalg.norm(after)
            scale = self.pre_takeoff_penalty_scale if self.ground_start and not self.took_off else 1.
            camera_penalty = scale * self._camera_penalty(end)
            reward = (min(progress, 99. * sim.dt)
                      - scale * 0.001 * np.linalg.norm(sim.get_angular_velocity())
                      - camera_penalty)
        if not terminated:
            reward += takeoff_reward
        truncated = sim.get_time() >= self.time_limit and not terminated
        info = {"gate_passed": passed, "camera_penalty": float(camera_penalty),
                "gate_distance": gate_distance, "reason": "time_limit" if truncated else reason}
        return self._observation(), float(reward), terminated, truncated, info


if __name__ == "__main__":
    simulator = DroneSimulator()
    simulator.set_control(roll=1500, pitch=1500, yaw=1500, throttle=1600)
    for _ in range(100):
        simulator.update()
    position, quaternion = simulator.get_pose()
    print("Position:", position)
    print("Quaternion:", quaternion)
