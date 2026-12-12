"""4入力のドローンシミュレーター。"""

import json
import os

import numpy as np


class DroneSimulator:
    """Fixed-step simulation with body-to-world quaternion (w, x, y, z)."""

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

    def reset(self):
        """Reset the vehicle state and control input."""
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self._angular_velocity = np.zeros(3)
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
