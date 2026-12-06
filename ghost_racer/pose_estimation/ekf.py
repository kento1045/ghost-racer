"""Gate/IMU EKF and a configurable training surrogate. Requires NumPy.

Frames: world NED, body FRD. Quaternion [w,x,y,z] rotates body to world.
All times are seconds on the same monotonic/simulation clock. SI units.
"""
from dataclasses import dataclass, field, replace
from bisect import bisect_left, bisect_right
from collections import deque
from functools import partial
from typing import Optional, Sequence

import numpy as np


def _vec(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected {n} finite elements")
    return a.copy()


def _time(value):
    t = float(value)
    if not np.isfinite(t):
        raise ValueError("Timestamp must be finite")
    return t


def _quat(q):
    q = _vec(q, 4)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("Zero quaternion")
    return q / n


def _mul(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def _exp(v):
    n = np.linalg.norm(v)
    if n < 1e-10:
        return _quat(np.r_[1.0, 0.5 * v])
    return np.r_[np.cos(n / 2), np.sin(n / 2) * v / n]


def _rot(q):
    w, x, y, z = _quat(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _sym(p):
    return (p + p.T) * 0.5


def _cov(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n, n) or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected finite {n}x{n} covariance")
    if not np.allclose(a, a.T, atol=1e-10) or np.linalg.eigvalsh(a).min() < -1e-10:
        raise ValueError("Covariance must be symmetric positive semidefinite")
    return _sym(a)


def _default_p():
    return np.diag(
        np.r_[
            np.full(3, 0.1**2),
            np.full(3, 0.2**2),
            np.full(4, 0.03**2),
            np.full(3, 0.1**2),
            np.full(3, 0.02**2),
        ]
    )


def _default_q():
    # Continuous-time noise spectral densities: accel, gyro, bias random walks.
    return np.diag(np.repeat([0.12**2, 0.015**2, 0.01**2, 0.002**2], 3))


def _normalize_state(x, p):
    x = x.copy()
    q = x[6:10]
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("Invalid orientation state")
    q = q / n
    j = np.eye(16)
    j[6:10, 6:10] = (np.eye(4) - np.outer(q, q)) / n
    x[6:10] = q
    return x, _sym(j @ p @ j.T)


def _tangent(q):
    # Jacobian of q * exp(delta_theta) at zero (body-frame rotation error).
    w, x, y, z = q
    return 0.5 * np.array([[-x, -y, -z], [w, -z, y], [z, w, -x], [-y, x, w]])


def _skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _right_product(q):
    """Matrix taking an initial quaternion to its product with q on the right."""
    w, v = q[0], q[1:]
    result = np.eye(4) * w
    result[0, 1:] = -v
    result[1:, 0] = v
    result[1:, 1:] -= _skew(v)
    return result


def _right_jacobian(angle):
    """Derivative of the rotation exponential in the rotated body frame."""
    theta = np.linalg.norm(angle)
    cross = _skew(angle)
    if theta < 1e-4:
        return np.eye(3) - 0.5 * cross + (cross @ cross) / 6
    return (
        np.eye(3)
        - (1 - np.cos(theta)) / theta**2 * cross
        + (theta - np.sin(theta)) / theta**3 * (cross @ cross)
    )


@dataclass
class EKFConfig:
    initial_covariance: np.ndarray = field(default_factory=_default_p)
    process_noise: np.ndarray = field(default_factory=_default_q)
    gravity: float = 9.80665
    history_seconds: float = 1.0
    max_prediction_step: float = 0.02
    max_imu_gap: float = 0.15
    max_position_std: float = 1.0
    max_visual_age: float = 2.0
    nis_position: float = 16.27  # approximate chi-square 3 dof, 99.9%
    nis_pose: float = 22.46  # approximate chi-square 6 dof, 99.9%


@dataclass
class Gate:
    position: Sequence[float]
    orientation: Sequence[float]  # gate local X is plane normal


@dataclass
class MockEKFConfig:
    gates: Sequence[Gate] = field(default_factory=tuple)
    camera_position_body: Sequence[float] = (0.0, 0.0, 0.0)
    camera_forward_body: Sequence[float] = (1.0, 0.0, 0.0)
    camera_fov_deg: float = 120.0  # circular cone approximation
    max_view_angle_deg: float = 75.0
    max_gate_distance: float = 8.0
    detection_probability: float = 0.9
    camera_hz: float = 60.0
    imu_hz: float = 45.0
    output_delay: float = 0.02
    position_noise_std: float = 0.015
    velocity_noise_std: float = 0.04
    attitude_noise_std: float = 0.01
    gyro_noise_std: float = 0.015
    accel_bias_std: float = 0.05
    gyro_bias_std: float = 0.005
    accel_bias_walk: float = 0.015
    gyro_bias_walk: float = 0.001
    position_walk: float = 0.015
    velocity_walk: float = 0.03
    attitude_walk: float = 0.005
    correction_gain: float = 0.65
    max_visual_age: float = 2.0
    max_position_std: float = 1.0
    noise_distribution: str = "normal"


@dataclass
class EKFState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    covariance: Optional[np.ndarray] = None
    timestamp: float = 0.0
    is_valid: bool = False


def _copy_state(s):
    return replace(
        s,
        position=s.position.copy(),
        velocity=s.velocity.copy(),
        orientation=s.orientation.copy(),
        angular_velocity=s.angular_velocity.copy(),
        acceleration_bias=s.acceleration_bias.copy(),
        angular_velocity_bias=s.angular_velocity_bias.copy(),
        covariance=None if s.covariance is None else s.covariance.copy(),
    )


@dataclass
class _Snapshot:
    x: np.ndarray
    p: np.ndarray
    t: float
    gyro: np.ndarray
    visual_t: float
    imu_seen: bool = False
    gap: bool = False


class EKFEstimator:
    """16-component additive quaternion EKF, with bounded delayed-observation replay."""

    def __init__(self, config):
        self.c = config
        self.q = _cov(config.process_noise, 12)
        limits = (
            config.history_seconds,
            config.max_prediction_step,
            config.max_imu_gap,
            config.max_position_std,
            config.max_visual_age,
            config.gravity,
            config.nis_position,
            config.nis_pose,
        )
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError("EKF time/limit parameters must be positive")
        self.base = None
        self.current = None
        self.imus = []
        self.observations = []
        self.snapshots = []
        self.serial = 0

    def reset(self, initial_state, seed=None):
        s = initial_state
        x = np.r_[
            _vec(s.position, 3),
            _vec(s.velocity, 3),
            _quat(s.orientation),
            _vec(s.acceleration_bias, 3),
            _vec(s.angular_velocity_bias, 3),
        ]
        p = _cov(self.c.initial_covariance if s.covariance is None else s.covariance, 16)
        x, p = _normalize_state(x, p)
        t = _time(s.timestamp)
        gyro = _vec(s.angular_velocity, 3) + x[13:16]
        self.base = _Snapshot(x, p, t, gyro, t if s.is_valid else -np.inf)
        self.current = self.base
        self.imus, self.observations, self.snapshots = [], [], []
        self.serial = 0

    def _require_reset(self):
        if self.current is None:
            raise RuntimeError("Call reset() before using the estimator")

    def _propagate(self, x, covariance, acceleration, gyro, dt):
        """Midpoint integration and its discrete state/noise Jacobians."""
        q = x[6:10]
        angle = (gyro - x[13:16]) * dt
        force = acceleration - x[10:13]
        half_turn = _right_product(_exp(angle / 2))
        mid = half_turn @ q
        rotation = _rot(mid)
        turn = _right_product(_exp(angle))
        next_q = turn @ q
        world_acceleration = rotation @ force + [0.0, 0.0, self.c.gravity]
        y = x.copy()
        y[:3] += dt * x[3:6] + 0.5 * dt**2 * world_acceleration
        y[3:6] += dt * world_acceleration
        y[6:10] = next_q

        force_angle = -rotation @ _skew(force)
        force_q = force_angle @ (4 * _tangent(mid).T) @ half_turn
        force_bg = -force_angle @ _right_jacobian(angle / 2) * (dt / 2)
        attitude_bg = -_tangent(next_q) @ _right_jacobian(angle) * dt
        transition = np.eye(16)
        transition[:3, 3:6] = dt * np.eye(3)
        for rows, scale in ((slice(0, 3), 0.5 * dt**2), (slice(3, 6), dt)):
            transition[rows, 6:10] = scale * force_q
            transition[rows, 10:13] = -scale * rotation
            transition[rows, 13:16] = scale * force_bg
        transition[6:10, 6:10] = turn
        transition[6:10, 13:16] = attitude_bg

        noise = np.zeros((16, 12))
        noise[:10, :6] = transition[:10, 10:16] / dt
        noise[10:, 6:] = np.eye(6)
        predicted = transition @ covariance @ transition.T + dt * noise @ self.q @ noise.T
        return _normalize_state(y, predicted)

    def _predict(self, s, acceleration, gyro, t):
        x, p = s.x, s.p
        remaining = t - s.t
        while remaining > 1e-12:
            dt = min(remaining, self.c.max_prediction_step)
            x, p = self._propagate(x, p, acceleration, gyro, dt)
            remaining -= dt
        return _Snapshot(x, p, t, gyro, s.visual_t, True, s.gap)

    def _correct(self, s, pos, ori, cov):
        x, p = s.x, s.p
        if ori is None:
            z = pos
            h = np.eye(16)[:3]
            threshold = self.c.nis_position
        else:
            sign = 1.0 if ori @ x[6:10] >= 0 else -1.0
            z = np.r_[pos, sign * ori]
            h = np.eye(16)[[0, 1, 2, 6, 7, 8, 9]]
            d = np.diag([1.0, 1.0, 1.0, sign, sign, sign, sign])
            cov = d @ cov @ d
            threshold = self.c.nis_pose
        residual = z - h @ x
        if ori is not None:
            tangent = np.eye(7)
            tangent[3:, 3:] -= np.outer(x[6:10], x[6:10])
            residual = tangent @ residual
            h = tangent @ h
            cov = tangent @ cov @ tangent.T
        return self._correct_measurement(s, residual, h, cov, threshold)

    def _correct_measurement(self, s, residual, h, cov, threshold):
        x, p = s.x, s.p
        innovation = _sym(h @ p @ h.T + cov)
        # Pseudoinverse accommodates rank-three quaternion tangent covariance.
        inv = np.linalg.pinv(innovation, hermitian=True)
        nis = float(residual @ inv @ residual)
        if nis > threshold or not np.allclose(innovation @ inv @ residual, residual, atol=1e-8):
            return s, False
        k = p @ h.T @ inv
        a = np.eye(16) - k @ h
        xx, pp = _normalize_state(x + k @ residual, a @ p @ a.T + k @ cov @ k.T)
        return replace(s, x=xx, p=pp, visual_t=s.t), True

    def _correct_gate_lines(self, s, points, normals, offset, deviations):
        rotation = _rot(s.x[6:10])
        relative = (points - s.x[:3]) @ rotation
        residual = -np.einsum("ij,ij->i", normals, relative - offset)
        h = np.zeros((len(points), 16))
        h[:, :3] = -normals @ rotation.T
        h[:, 6:10] = np.cross(normals, relative) @ (4 * _tangent(s.x[6:10]).T)
        # Conservative four-sigma bound for a chi-square innovation with N constraints.
        threshold = len(points) + 4 * np.sqrt(2 * len(points))
        return self._correct_measurement(s, residual, h, np.diag(deviations**2), threshold)

    def _replay(self, timestamp, serial):
        # A cached IMU snapshot contains every accepted observation up to its time.
        first = bisect_left(self.snapshots, timestamp, key=lambda sample: sample.t)
        state = self.snapshots[first - 1] if first else self.base
        observations = self.observations
        index = bisect_right(observations, state.t, key=lambda obs: obs[0]) if first else 0
        accepted = False

        def correct_at(prediction, observation):
            nonlocal accepted
            _, identifier, correct = observation
            corrected, valid = correct(prediction)
            if identifier == serial:
                accepted = valid
            return corrected if valid else None

        while index < len(observations) and observations[index][0] == state.t:
            state = correct_at(state, observations[index]) or state
            index += 1
        for i in range(first, len(self.imus)):
            t, acceleration, gyro = self.imus[i]
            gap = t - state.t > self.c.max_imu_gap
            while index < len(observations) and observations[index][0] <= t:
                event = observations[index]
                prediction = self._predict(state, acceleration, gyro, event[0])
                # Rejecting an outlier must not split the integration interval.
                state = correct_at(prediction, event) or state
                index += 1
            state = replace(self._predict(state, acceleration, gyro, t), gap=gap)
            self.snapshots[i] = state
        self.current = state
        return accepted

    def _prune(self):
        cutoff = self.current.t - self.c.history_seconds
        n = 0
        for s in self.snapshots:
            if s.t > cutoff:
                break
            n += 1
        if n:
            self.base = self.snapshots[n - 1]
            self.imus = self.imus[n:]
            self.snapshots = self.snapshots[n:]
            self.observations = [o for o in self.observations if o[0] > self.base.t]

    def update_imu(self, acceleration, angular_velocity, timestamp):
        self._require_reset()
        t = _time(timestamp)
        a = _vec(acceleration, 3)
        g = _vec(angular_velocity, 3)
        if t <= self.current.t:
            raise ValueError("IMU timestamps must strictly increase")
        gap = t - self.current.t > self.c.max_imu_gap
        self.current = replace(self._predict(self.current, a, g, t), gap=gap)
        self.imus.append((t, a, g))
        self.snapshots.append(self.current)
        self._prune()

    def update_pnp(self, position, orientation, covariance, timestamp):
        self._require_reset()
        t = _time(timestamp)
        pos = _vec(position, 3)
        ori = None if orientation is None else _quat(orientation)
        cov = _cov(covariance, 3 if ori is None else 7)
        return self._update_visual(partial(self._correct, pos=pos, ori=ori, cov=cov), t)

    def update_gate_lines(self, points, normals, offset, deviations, timestamp):
        """Fuse NED map points with FRD bearing planes; offsets/deviations are metres."""
        self._require_reset()
        points, normals, deviations = [np.array(value, dtype=float, copy=True)
                                       for value in (points, normals, deviations)]
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
                or normals.shape != points.shape or deviations.shape != (len(points),)
                or not all(np.isfinite(value).all() for value in (points, normals, deviations))
                or not np.allclose(np.linalg.norm(normals, axis=1), 1)
                or (deviations <= 0).any()):
            raise ValueError("Expected finite gate points, unit plane normals and positive deviations")
        correct = partial(self._correct_gate_lines, points=points, normals=normals,
                          offset=_vec(offset, 3), deviations=deviations)
        return self._update_visual(correct, _time(timestamp))

    def _update_visual(self, correct, t):
        if t < self.base.t or t > self.current.t:
            return False  # future observations must be retried by caller
        i = self.serial
        self.serial += 1
        self.observations.append((t, i, correct))
        self.observations.sort(key=lambda o: (o[0], o[1]))
        return self._replay(t, i)

    def state_at(self, timestamp):
        """Replay the enclosing IMU interval up to the camera exposure time."""
        self._require_reset()
        if timestamp < self.base.t or timestamp > self.current.t:
            return None
        idx = bisect_right(self.snapshots, timestamp, key=lambda sample: sample.t)
        snapshot = self.snapshots[idx-1] if idx else self.base
        if snapshot.t < timestamp:
            _, acceleration, gyro = self.imus[idx]
            first = bisect_right(self.observations, snapshot.t, key=lambda obs: obs[0])
            for t, _, correct in self.observations[first:]:
                if t > timestamp:
                    break
                prediction = self._predict(snapshot, acceleration, gyro, t)
                corrected, accepted = correct(prediction)
                if accepted:
                    snapshot = corrected
            snapshot = self._predict(snapshot, acceleration, gyro, timestamp)
        return self._state(snapshot)

    def get_state(self):
        self._require_reset()
        return self._state(self.current)

    def _state(self, s):
        x = s.x
        valid = (
            s.imu_seen
            and not s.gap
            and s.t - s.visual_t <= self.c.max_visual_age
            and np.sqrt(max(0.0, np.max(np.diag(s.p)[:3]))) <= self.c.max_position_std
        )
        return EKFState(
            x[:3].copy(),
            x[3:6].copy(),
            x[6:10].copy(),
            s.gyro - x[13:16],
            x[10:13].copy(),
            x[13:16].copy(),
            s.p.copy(),
            s.t,
            bool(valid),
        )


def camera_pose(position, orientation, camera_offset, camera_forward):
    """Return the camera origin and optical axis in the world frame."""
    rotation = _rot(orientation)
    return position + rotation @ camera_offset, rotation @ camera_forward


class MockEKFEstimator:
    """Cheap correlated output-error model, not an actual Kalman filter."""

    def __init__(self, config):
        self.c = config
        if config.noise_distribution not in ("normal", "uniform"):
            raise ValueError("Invalid mock noise distribution")
        limits = (
            config.camera_hz,
            config.imu_hz,
            config.max_gate_distance,
            config.max_visual_age,
            config.max_position_std,
        )
        noise = (
            config.position_noise_std,
            config.velocity_noise_std,
            config.attitude_noise_std,
            config.gyro_noise_std,
            config.accel_bias_std,
            config.gyro_bias_std,
            config.accel_bias_walk,
            config.gyro_bias_walk,
            config.position_walk,
            config.velocity_walk,
            config.attitude_walk,
            config.output_delay,
        )
        if not np.isfinite(limits + noise).all() or min(limits) <= 0 or min(noise) < 0:
            raise ValueError("Invalid mock timing or limits")
        if not 0 <= config.detection_probability <= 1 or not 0 <= config.correction_gain <= 1:
            raise ValueError("Probabilities/gain must be in [0,1]")
        if not 0 < config.camera_fov_deg <= 180 or not 0 < config.max_view_angle_deg <= 90:
            raise ValueError("Invalid camera/view angle")
        self.gates = [(_vec(g.position, 3), _rot(g.orientation)[:, 0]) for g in config.gates]
        self.cam_pos = _vec(config.camera_position_body, 3)
        self.cam_forward = _vec(config.camera_forward_body, 3)
        n = np.linalg.norm(self.cam_forward)
        if n < 1e-12:
            raise ValueError("Invalid camera direction")
        self.cam_forward /= n
        self.last_t = None

    def _noise(self, std):
        if self.c.noise_distribution == "uniform":
            bound = np.sqrt(3.0) * std
            return self.rng.uniform(-bound, bound, 3)
        return self.rng.normal(0, std, 3)

    def reset(self, initial_state, seed=None):
        c = self.c
        self.rng = np.random.default_rng(seed)
        self.last_t = _time(initial_state.timestamp)
        self.next_imu = self.last_t
        self.next_cam = self.last_t
        self.last_sample = self.last_t
        self.last_visual = self.last_t if initial_state.is_valid else -np.inf
        self.ep = self._noise(c.position_noise_std)
        self.ev = self._noise(c.velocity_noise_std)
        self.eq = self._noise(c.attitude_noise_std)
        self.ba = self._noise(c.accel_bias_std)
        self.bg = self._noise(c.gyro_bias_std)
        # Latent sensor biases and their approximate estimated counterparts.
        self.ba_hat = np.zeros(3)
        self.bg_hat = np.zeros(3)
        self.var = np.repeat(
            [c.position_noise_std**2, c.velocity_noise_std**2, c.attitude_noise_std**2], 3
        )
        self.bias_var = np.repeat([c.accel_bias_std**2, c.gyro_bias_std**2], 3)
        self.buffer = deque()
        self.previous_truth = (
            self.last_t,
            _vec(initial_state.position, 3),
            _vec(initial_state.velocity, 3),
            _quat(initial_state.orientation),
            _vec(initial_state.angular_velocity, 3),
        )
        self.update_ground_truth(*self.previous_truth[1:], self.last_t)
        if self.buffer:
            self.output = replace(self.buffer[0], is_valid=False)

    def _visible(self, pos, q):
        if not self.gates:
            return True  # geometry-free mode: constant detection probability
        origin, axis = camera_pose(pos, q, self.cam_pos, self.cam_forward)
        for gp, normal in self.gates:
            d = gp - origin
            distance = np.linalg.norm(d)
            if distance < 1e-9 or distance > self.c.max_gate_distance:
                continue
            direction = d / distance
            if axis @ direction < np.cos(np.deg2rad(self.c.camera_fov_deg / 2)):
                continue
            if abs(normal @ direction) < np.cos(np.deg2rad(self.c.max_view_angle_deg)):
                continue
            return True
        return False

    def _truth_at(self, old, new, t):
        u = np.clip((t - old[0]) / max(new[0] - old[0], 1e-12), 0.0, 1.0)
        q = new[3] if old[3] @ new[3] >= 0 else -new[3]
        return (
            old[1] * (1 - u) + new[1] * u,
            old[2] * (1 - u) + new[2] * u,
            _quat(old[3] * (1 - u) + q * u),
            old[4] * (1 - u) + new[4] * u,
        )

    def _evolve(self, t, q):
        c = self.c
        dt = max(0.0, t - self.last_sample)
        root = np.sqrt(dt)
        acc_error = _rot(q) @ (self.ba - self.ba_hat)
        self.ep += self.ev * dt + 0.5 * acc_error * dt * dt + self._noise(c.position_walk * root)
        self.ev += acc_error * dt + self._noise(c.velocity_walk * root)
        self.eq += (self.bg - self.bg_hat) * dt + self._noise(c.attitude_walk * root)
        self.ba += self._noise(c.accel_bias_walk * root)
        self.bg += self._noise(c.gyro_bias_walk * root)
        self.var[:3] += self.var[3:6] * dt * dt + c.position_walk**2 * dt
        self.var[3:6] += self.bias_var[:3] * dt * dt + c.velocity_walk**2 * dt
        self.var[6:9] += self.bias_var[3:] * dt * dt + c.attitude_walk**2 * dt
        self.bias_var += np.repeat([c.accel_bias_walk**2, c.gyro_bias_walk**2], 3) * dt
        self.last_sample = t

    def _camera(self, t, pos, q):
        c = self.c
        if self._visible(pos, q) and self.rng.random() < c.detection_probability:
            k = c.correction_gain
            self.last_visual = t
            self.ep *= 1 - k
            self.ev *= 1 - k
            self.eq *= 1 - k
            # Surrogate for indirect bias correction; not an EKF estimate.
            self.ba_hat += 0.05 * k * (self.ba - self.ba_hat)
            self.bg_hat += 0.05 * k * (self.bg - self.bg_hat)
            self.bias_var *= (1 - 0.05 * k) ** 2
            floor = np.repeat(
                [c.position_noise_std**2, c.velocity_noise_std**2, c.attitude_noise_std**2], 3
            )
            self.var = (1 - k) ** 2 * self.var + k * k * floor

    def _sample(self, t, pos, vel, q, gyro):
        c = self.c
        attitude = _quat(_mul(q, _exp(self.eq + self._noise(c.attitude_noise_std))))
        p = np.zeros((16, 16))
        p[:6, :6] = np.diag(
            self.var[:6] + np.repeat([c.position_noise_std**2, c.velocity_noise_std**2], 3)
        )
        j = _tangent(attitude)
        p[6:10, 6:10] = j @ np.diag(self.var[6:] + c.attitude_noise_std**2) @ j.T
        p[10:, 10:] = np.diag(self.bias_var)
        valid = (
            t - self.last_visual <= c.max_visual_age
            and np.sqrt(np.max(np.diag(p)[:3])) <= c.max_position_std
        )
        self.buffer.append(
            EKFState(
                pos + self.ep + self._noise(c.position_noise_std),
                vel + self.ev + self._noise(c.velocity_noise_std),
                attitude,
                gyro + self.bg - self.bg_hat + self._noise(c.gyro_noise_std),
                self.ba_hat.copy(),
                self.bg_hat.copy(),
                p,
                t,
                bool(valid),
            )
        )

    def update_ground_truth(self, position, velocity, orientation, angular_velocity, timestamp):
        if self.last_t is None:
            raise RuntimeError("Call reset() first")
        t = _time(timestamp)
        if t < self.last_t:
            raise ValueError("Ground truth time must not go backwards")
        new = (
            t,
            _vec(position, 3),
            _vec(velocity, 3),
            _quat(orientation),
            _vec(angular_velocity, 3),
        )
        while min(self.next_imu, self.next_cam) <= t + 1e-10:
            st = min(self.next_imu, self.next_cam)
            pos, vel, q, g = self._truth_at(self.previous_truth, new, st)
            self._evolve(st, q)
            if self.next_cam <= st + 1e-10:
                self._camera(st, pos, q)
                self.next_cam += 1 / self.c.camera_hz
            if self.next_imu <= st + 1e-10:
                self._sample(st, pos, vel, q, g)
                self.next_imu += 1 / self.c.imu_hz
        self.last_t = t
        self.previous_truth = new
        while self.buffer and self.buffer[0].timestamp <= t - self.c.output_delay + 1e-10:
            self.output = self.buffer.popleft()

    def get_state(self):
        if self.last_t is None:
            raise RuntimeError("Call reset() first")
        return _copy_state(self.output)


class EKF:
    """Facade. Choose mock at construction; call reset before the first update."""

    def __init__(self, config=None, mock=False, mock_config=None):
        self._mock = bool(mock)
        if self._mock:
            self._estimator = MockEKFEstimator(mock_config or MockEKFConfig())
        else:
            if mock_config is not None:
                raise ValueError("mock_config requires mock=True")
            self._estimator = EKFEstimator(config or EKFConfig())

    @property
    def mock(self):
        return self._mock

    def reset(self, initial_state, seed=None):
        self._estimator.reset(initial_state, seed)

    def update_imu(self, acceleration, angular_velocity, timestamp):
        if self.mock:
            raise RuntimeError("update_imu is only available in normal mode")
        self._estimator.update_imu(acceleration, angular_velocity, timestamp)

    def update_pnp(self, position, orientation, covariance, timestamp):
        if self.mock:
            raise RuntimeError("update_pnp is only available in normal mode")
        return self._estimator.update_pnp(position, orientation, covariance, timestamp)

    def update_ground_truth(self, position, velocity, orientation, angular_velocity, timestamp):
        if not self.mock:
            raise RuntimeError("update_ground_truth is only available in mock mode")
        self._estimator.update_ground_truth(
            position, velocity, orientation, angular_velocity, timestamp
        )

    def get_state(self):
        return self._estimator.get_state()
