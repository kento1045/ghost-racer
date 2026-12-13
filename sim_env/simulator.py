import json
import os

import gymnasium as gym
import numpy as np


class DroneSimulator:
    def __init__(self, model_path, update_hz=100.0):
        """Load model parameters from JSON and initialize a fixed timestep."""
        # 更新周波数 [Hz]
        self.update_hz = self._positive_number(update_hz, "update_hz")
        self.dt = 1.0 / self.update_hz

        self.camera_tilt_deg = None            # カメラの上向き角度 [deg]
        self.mass = None                       # バッテリー込みの質量 [kg]
        self.gravity = None                    # 重力加速度 [m/s²]
        self.max_thrust = None                 # 静止時の最大総推力 [N]（推定値）
        self.expo = None                       # 各軸のスティックエキスポ [0–1]
        self.max_rate = None                   # 各軸の最大指令角速度 [deg/s]
        self.rate_tau = None                   # 各軸の角速度応答時定数 [s]（推定値）
        self.thrust_tau = None                 # 総推力の応答時定数 [s]（推定値）
        self._max_step = None                  # 積分の最大時間刻み [s]
        self._throttle_exponent = None         # スロットルから推力へ換算する指数
        self._max_angular_acceleration = None  # 各軸の角加減速上限 [deg/s²]
        self._min_rate_authority = None        # 無推力・最大推力時の回転応答倍率
        self._linear_drag = None               # 速度に比例する抵抗係数 [kg/s]（前後・左右・上下）
        self._quadratic_drag = None            # 速度の二乗に比例する抵抗係数 [kg/m]（前後・左右・上下）
        self._axial_thrust_gain = None         # 機体上方向の移動速度による推力補正の最大比率
        self._lateral_thrust_gain = None       # 機体の前後・左右移動による推力増加の最大比率
        self._thrust_speed_scale = None        # 推力補正の基準速度 [m/s]
        self._floor_friction = None            # 床の滑り摩擦係数（null で床接触を無効化）

        self._load_model(model_path)
        self.reset()

    def _load_model(self, model_path):
        """Read the vehicle model JSON and set its parameters."""
        with open(model_path, "r", encoding="utf-8") as model_file:
            model = json.load(model_file)

        self.model_config = model
        self.camera_tilt_deg = model["camera_tilt_deg"]
        self.mass = self._positive_number(model["mass"], "mass")
        self.gravity = self._positive_number(model["gravity"], "gravity")
        self.max_thrust = self._positive_number(model["max_thrust"], "max_thrust")
        expo = model.get("expo", {})
        if not isinstance(expo, dict):
            raise ValueError("expo must be an object")
        self.expo = np.array([
            self._fraction(expo.get(axis, 0.0), f"expo.{axis}")
            for axis in ("roll", "pitch", "yaw")
        ])
        self.max_rate = np.deg2rad(self._axis_values(model, "max_rate"))
        self.rate_tau = self._axis_values(model, "rate_time_constant")
        self.thrust_tau = self._positive_number(
            model["thrust_time_constant"], "thrust_time_constant"
        )
        physics = model["physics"]
        if not isinstance(physics, dict):
            raise ValueError("physics must be an object")
        self._max_step = self._positive_number(physics["max_step_s"], "max_step_s")
        self._throttle_exponent = self._positive_number(
            physics["throttle_exponent"], "throttle_exponent"
        )
        self._max_angular_acceleration = np.deg2rad(
            self._axis_values(physics, "max_angular_acceleration_deg_s2")
        )
        self._min_rate_authority = self._fraction(
            physics["min_rate_authority"], "min_rate_authority"
        )
        for key in ("linear_drag_kg_s", "quadratic_drag_kg_m"):
            values = physics[key]
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError(f"{key} must have three FLU components")
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{key} must contain real numbers")
                if not np.isfinite(value) or value < 0.0:
                    raise ValueError(f"{key} must be finite and nonnegative")
        self._linear_drag = np.array(physics["linear_drag_kg_s"], dtype=float)
        self._quadratic_drag = np.array(physics["quadratic_drag_kg_m"], dtype=float)
        self._axial_thrust_gain = self._fraction(
            physics["axial_thrust_gain"], "axial_thrust_gain"
        )
        self._lateral_thrust_gain = self._fraction(
            physics["lateral_thrust_gain"], "lateral_thrust_gain"
        )
        self._thrust_speed_scale = self._positive_number(
            physics["thrust_speed_scale_m_s"], "thrust_speed_scale_m_s"
        )
        floor_friction = physics.get("floor_friction_coefficient")
        self._floor_friction = None if floor_friction is None else self._fraction(
            floor_friction, "floor_friction_coefficient"
        )

    @staticmethod
    def _positive_number(value, name):
        """Validate a strictly positive, finite numeric parameter."""
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0.0):
            raise ValueError(f"{name} must be positive and finite")
        return float(value)

    @classmethod
    def _axis_values(cls, model, name):
        """Read roll, pitch and yaw parameters in that order."""
        return np.array([
            cls._positive_number(model[name][axis], f"{name}.{axis}")
            for axis in ("roll", "pitch", "yaw")
        ], dtype=float)

    @staticmethod
    def _fraction(value, name):
        """Validate a dimensionless coefficient in [0, 1]."""
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1")
        return float(value)

    def reset(self, *, position=(0, 0, 0), velocity=(0, 0, 0),
              quaternion=(1, 0, 0, 0), angular_velocity=(0, 0, 0)):
        """Set world position/velocity, body-to-world attitude and FLU body rates."""
        def vector(values, size):
            array = np.array(values, dtype=float, copy=True)
            if array.shape != (size,) or not np.isfinite(array).all():
                raise ValueError(f"Expected {size} finite state components")
            return array

        pos = vector(position, 3)
        vel = vector(velocity, 3)
        rates = vector(angular_velocity, 3)
        q = vector(quaternion, 4)
        norm = np.linalg.norm(q)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Expected a nonzero orientation quaternion")
        self._position, self._velocity = pos, vel
        self._quaternion, self._angular_velocity = q / norm, rates
        self.ground_contact_speed = 0.0
        self.body_accel_z = 0.0
        self._thrust = 0.0
        self._control = np.zeros(4)
        self._step_count = 0

    def set_control(self, roll, pitch, yaw, throttle):
        """Set 1000–2000 stick commands, with 1500 centered and at half throttle."""
        values = np.array([roll, pitch, yaw, throttle], dtype=float)
        if (values.shape != (4,) or not np.all(np.isfinite(values))
                or np.any(values < 1000.0) or np.any(values > 2000.0)):
            raise ValueError("Control input must be between 1000 and 2000")
        sticks = (values[:3] - 1500.0) / 500.0
        values[:3] = (1.0 - self.expo) * sticks + self.expo * sticks**3
        values[3] = (values[3] - 1000.0) / 1000.0
        self._control = values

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
        """Advance simulation time by one fixed step, without waiting."""
        self.ground_contact_speed = 0.0
        # Bound the integration step for the explicitly evaluated drag/contact.
        substeps = max(1, int(np.ceil(self.dt / self._max_step)))
        dt = self.dt / substeps
        for _ in range(substeps):
            self._advance(dt)
        self._step_count += 1

    def _advance(self, dt):
        roll, pitch, yaw, throttle = self._control
        target_thrust = throttle**self._throttle_exponent * self.max_thrust
        self._thrust += (target_thrust - self._thrust) * (
            -np.expm1(-dt / self.thrust_tau)
        )

        # Right-handed FLU body axes: forward, left, up.
        # Positive stick commands mean right roll, nose down, right yaw.
        target_rate = np.array([roll, pitch, -yaw]) * self.max_rate
        # Estimate two-sided control headroom from filtered collective output.
        thrust_fraction = np.clip(self._thrust / self.max_thrust, 0.0, 1.0)
        headroom = 4.0 * thrust_fraction * (1.0 - thrust_fraction)
        authority = self._min_rate_authority + (
            1.0 - self._min_rate_authority
        ) * headroom
        rate_alpha = -np.expm1(-dt * authority / self.rate_tau)
        rate_delta = (target_rate - self._angular_velocity) * rate_alpha
        max_delta = self._max_angular_acceleration * authority * dt
        rate_delta = np.clip(rate_delta, -max_delta, max_delta)
        self._angular_velocity += rate_delta

        # Integrate body angular velocity into the body-to-world rotation.
        speed = np.linalg.norm(self._angular_velocity)
        half_angle = 0.5 * speed * dt
        scale = np.sin(half_angle) / speed if speed else 0.5 * dt
        delta = np.empty(4)
        delta[0] = np.cos(half_angle)
        delta[1:] = self._angular_velocity * scale
        q = self._multiply_quaternions(self._quaternion, delta)
        self._quaternion = q / np.linalg.norm(q)

        # The third column rotates the body +Z thrust vector into world axes.
        w, x, y, z = self._quaternion
        thrust_direction = np.array([
            2.0 * (x*z + w*y),
            2.0 * (y*z - w*x),
            1.0 - 2.0 * (x*x + y*y),
        ])
        acceleration = self._aerodynamic_force(thrust_direction) / self.mass
        acceleration[2] -= self.gravity

        # Integrate translation under the force evaluated at this step.
        self._position += self._velocity * dt + 0.5 * acceleration * dt**2
        self._velocity += acceleration * dt
        if self._position[2] <= 0:
            self.ground_contact_speed = max(self.ground_contact_speed, np.linalg.norm(self._velocity))
        if self._floor_friction is not None:
            self._apply_floor()

    def _aerodynamic_force(self, thrust_direction):
        """Return world force from collective thrust and drag in still air."""
        w, x, y, z = self._quaternion
        rotation = np.column_stack((
            [1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + w*z), 2.0 * (x*z - w*y)],
            [2.0 * (x*y - w*z), 1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + w*x)],
            thrust_direction,
        ))
        velocity = rotation.T @ self._velocity
        drag = -(self._linear_drag + self._quadratic_drag * np.abs(velocity)) * velocity

        # Bounded empirical correction to the still-air collective thrust.
        axial_flow = np.tanh(velocity[2] / self._thrust_speed_scale)
        lateral_flow = np.tanh(np.linalg.norm(velocity[:2]) / self._thrust_speed_scale)
        thrust_factor = (
            1.0 - self._axial_thrust_gain * axial_flow
            + self._lateral_thrust_gain * lateral_flow**2
        )
        drag[2] += self._thrust * thrust_factor
        # Body-Z specific force from thrust and drag (m/s²), before floor contact.
        self.body_accel_z = float(drag[2] / self.mass)
        return rotation @ drag

    def _apply_floor(self):
        """Resolve inelastic point contact at world z=0 with sliding friction."""
        if self._position[2] > 0.0:
            return
        self._position[2] = 0.0
        normal_delta = max(0.0, -self._velocity[2])
        self._velocity[2] += normal_delta
        horizontal_speed = np.linalg.norm(self._velocity[:2])
        if horizontal_speed > 0.0:
            friction_delta = self._floor_friction * normal_delta
            self._velocity[:2] *= max(0.0, 1.0 - friction_delta / horizontal_speed)

    def get_time(self):
        """Return elapsed simulation time in seconds."""
        return self._step_count * self.dt

    def get_position(self):
        """Return a copy of world position (x, y, z) in meters."""
        return self._position.copy()

    def get_quaternion(self):
        """Return a copy of body-to-world quaternion (w, x, y, z)."""
        return self._quaternion.copy()

    def get_pose(self):
        """Return 6DoF pose as (position, quaternion)."""
        return self.get_position(), self.get_quaternion()

    def get_velocity(self):
        """Return a copy of world velocity in m/s."""
        return self._velocity.copy()

    def get_angular_velocity(self):
        """Return a copy of body angular velocity in rad/s (FLU)."""
        return self._angular_velocity.copy()


class RaceEnv(gym.Env):
    """PPO gate race. Course poses are in ENU, local axes are forward/left/up."""

    time_limit = 30.
    takeoff_height = 0.10

    def __init__(self, model_path, course_path, *, lambda_perc=0.0):
        from ghost_racer.model import ACTION_LOW, ACTION_HIGH, OBSERVATION_SIZE
        from ghost_racer.pose_estimation.ekf import Gate, _rot

        with open(course_path, encoding="utf-8") as stream:
            course = json.load(stream)
        with open(model_path, encoding="utf-8") as stream:
            training = json.load(stream).get("TrainConfig", {})
        self.gate_bonus = float(training.get("gate_bonus", 1.0))
        self.takeoff_grace = training.get("takeoff_grace_s")
        if self.takeoff_grace is not None:
            self.takeoff_grace = DroneSimulator._positive_number(self.takeoff_grace, "takeoff_grace_s")
        # Defaults preserve rewards when evaluating older checkpoints.
        self.takeoff_climb_reward = float(training.get("takeoff_climb_reward", 0.0))
        self.takeoff_bonus = float(training.get("takeoff_bonus", 0.0))
        self.takeoff_failure_penalty = float(training.get("takeoff_failure_penalty", 10.0))
        self.pre_takeoff_penalty_scale = DroneSimulator._fraction(
            training.get("pre_takeoff_penalty_scale", 1.0), "pre_takeoff_penalty_scale"
        )
        self.practice_first_gate = training.get("first_gate_curriculum", False)
        self.simulator = DroneSimulator(model_path)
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
        sim.set_control(*(1500 + 500 * self.previous_action))
        sim.update()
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
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "tinywhoop_65mm.json")
    simulator = DroneSimulator(model_path=model_path, update_hz=100)
    simulator.set_control(roll=1500, pitch=1500, yaw=1500, throttle=1600)
    for _ in range(100):
        simulator.update()
    position, quaternion = simulator.get_pose()
    print("Position:", position)
    print("Quaternion:", quaternion)
