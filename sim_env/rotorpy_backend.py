"""Batched RPYT simulation. State uses RotorPy's ENU/FLU and XYZW convention."""
from copy import copy
import json
import math
from pathlib import Path

import torch

from sim_env.control_response import ControlResponse, action_to_rc
from third_party.rotorpy.multirotor import BatchedMultirotor, BatchedMultirotorParams

AIR65 = Path(__file__).with_name("air65_ii.json")
AXES = ("roll", "pitch", "yaw")


def positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return float(value)


def nonnegative(value, name):
    return 0.0 if value == 0 and not isinstance(value, bool) else positive(value, name)


def load_model(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(model, dict) or not isinstance(model.get("expo", {}), dict):
        raise ValueError("Expected model and expo objects")
    if "rotorpy" not in model:
        # Legacy 65 mm checkpoint configs lack rotor geometry and aero coefficients.
        model["rotorpy"] = json.loads(AIR65.read_text())["rotorpy"]
        model["rotorpy"]["tau_m"] = model["thrust_time_constant"]
    return model


class BatchedDroneSimulator:
    """step_rc and step_action advance all N environments and return live state tensors."""

    def __init__(self, model_path=AIR65, update_hz=100., *, num_envs=1,
                 device="cpu", dtype=torch.float32):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda", "mps"):
            raise ValueError("Expected cpu, cuda or mps")
        if dtype not in (torch.float32, torch.float64) or (self.device.type == "mps" and dtype != torch.float32):
            raise ValueError("Use float32, or float64 on CPU/CUDA for reference")
        if not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Check the GPU and PyTorch build.")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable. Check the GPU and PyTorch build.")
        self.num_envs = num_envs
        self.dtype = dtype
        self.update_hz = positive(update_hz, "update_hz")
        self.dt = 1 / self.update_hz
        self.idle_rc = self._tensor([1500, 1500, 1500, 1000])
        self._load_model(model_path)
        self.state = {key: torch.zeros(num_envs, size, device=self.device, dtype=dtype)
                      for key, size in (("x", 3), ("v", 3), ("q", 4), ("w", 3),
                                        ("wind", 3), ("rotor_speeds", 4))}
        self.ground_contact_speed = self.state["x"].new_zeros(num_envs)
        self.body_accel_z = torch.zeros_like(self.ground_contact_speed)
        self.steps = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.reset()

    def _tensor(self, data):
        return torch.as_tensor(data, dtype=self.dtype, device=self.device)

    def with_model(self, path):
        """Validate the new parameters without mutating the current session."""
        candidate = copy(self)
        candidate._load_model(path)
        return candidate

    def _load_model(self, path):
        model = self.model_config = load_model(path)
        p, r = model["physics"], model["rotorpy"]
        self.mass = positive(model["mass"], "mass")
        self.max_thrust = positive(model["max_thrust"], "max_thrust")
        self.gravity = positive(model["gravity"], "gravity")
        self.camera_tilt_deg = float(model["camera_tilt_deg"])
        if not math.isfinite(self.camera_tilt_deg):
            raise ValueError("Invalid camera tilt")
        friction = p.get("floor_friction_coefficient")
        self.floor_friction = None if friction is None else fraction(friction, "floor friction")
        exponent = positive(p["throttle_exponent"], "throttle_exponent")
        self.hover_throttle = (self.mass * self.gravity / self.max_thrust)**(1 / exponent)
        expo = [fraction(model.get("expo", {}).get(axis, 0.), axis) for axis in AXES]
        rates = [positive(model["max_rate"][axis], axis) for axis in AXES]
        rate_tau = [positive(model["rate_time_constant"][axis], axis) for axis in AXES]
        accel = [positive(p["max_angular_acceleration_deg_s2"][axis], axis) for axis in AXES]
        self.response = ControlResponse(
            self._tensor(expo), self._tensor(rates), self.max_thrust, exponent,
            self._tensor(accel).deg2rad() * self._tensor(rate_tau))
        tau = positive(r["tau_m"], "tau_m")
        # Limit RK4 steps relative to both the motor and feedback time scales.
        max_step = min(positive(p["max_step_s"], "max_step_s"), 1.25 * tau, 1.25 * min(rate_tau))
        self.substeps = math.ceil(self.dt / max_step)
        kd = nonnegative(r["k_d"], "k_d")
        inertia = [positive(x, "inertia") for x in r["inertia_kg_m2"]]
        drag = [nonnegative(x, "drag") for x in p["quadratic_drag_kg_m"]]
        if len(inertia) != 3 or len(drag) != 3:
            raise ValueError("Expected three inertia and drag components")
        params = BatchedMultirotorParams(
            mass=self.mass, gravity=self.gravity, max_thrust=self.max_thrust,
            wheelbase=positive(r["wheelbase_m"], "wheelbase_m"), inertia=inertia,
            rotor_speed_max=positive(r["rotor_speed_max_rad_s"], "rotor_speed_max_rad_s"),
            torque_thrust_ratio=positive(r["torque_thrust_ratio_m"], "torque_thrust_ratio_m"),
            tau_m=tau, k_w=[1 / t for t in rate_tau], drag=drag,
            rotor_drag=[kd, kd, nonnegative(r["k_z"], "k_z")],
            k_flap=nonnegative(r["k_flap"], "k_flap"), k_h=nonnegative(r["k_h"], "k_h"),
            device=self.device, dtype=self.dtype)
        self.vehicle = BatchedMultirotor(params)

    def reset(self, indices=None, **initial):
        """Reset all or selected rows. Optional RotorPy state fields are broadcastable."""
        rows = slice(None) if indices is None else torch.as_tensor(indices, device=self.device)
        if indices is not None and rows.dtype != torch.bool:
            rows = rows.long().reshape(-1)
        if initial.keys() - self.state.keys():
            raise ValueError("Unknown RotorPy state field")
        values = {}
        for key, data in initial.items():
            value = self._tensor(data)
            if value.shape[-1:] != self.state[key].shape[-1:]:
                raise ValueError(f"Invalid {key} components")
            value = value.expand_as(self.state[key][rows])
            if not torch.isfinite(value).all():
                raise ValueError(f"Invalid {key}")
            if key == "q":
                norm = value.norm(dim=-1, keepdim=True)
                if (norm == 0).any() or not torch.isfinite(norm).all():
                    raise ValueError("Expected a nonzero orientation quaternion")
                value = value / norm
            values[key] = value
        for key, field in self.state.items():
            field[rows] = values.get(key, 0.)
        if "q" not in values:
            self.state["q"][rows, 3] = 1.
        self.ground_contact_speed[rows] = 0.
        self.body_accel_z[rows] = 0.
        self.steps[rows] = 0
        return self.state

    def step_action(self, action):
        return self.step_rc(action_to_rc(self._tensor(action)))

    @torch.no_grad()
    def step_rc(self, rc):
        rc = self._tensor(rc)
        if rc.shape != (self.num_envs, 4):
            raise ValueError("Expected (num_envs, 4) RPYT commands")
        # Invalid rows idle independently without synchronizing GPU and host.
        valid = ((rc >= 1000) & (rc <= 2000)).all(dim=1, keepdim=True)
        rc = torch.where(valid, rc, self.idle_rc)
        self.ground_contact_speed.zero_()
        for _ in range(self.substeps):
            control = self.response(rc, self.state["w"])
            self.state = self.vehicle.step(self.state, control, self.dt / self.substeps)
            self._contact()
        self.body_accel_z = self.vehicle.body_accel_z
        self.steps += 1
        return self.state

    def _contact(self):
        """Inelastic ground contact with Coulomb sliding friction."""
        x, v = self.state["x"], self.state["v"]
        hit = x[:, 2] <= 0
        speed = torch.where(hit, v.norm(dim=-1), 0.)
        self.ground_contact_speed = torch.maximum(self.ground_contact_speed, speed)
        if self.floor_friction is None:
            return
        x[:, 2].clamp_min_(0)
        impulse = torch.where(hit, (-v[:, 2]).clamp_min(0), 0.)
        v[:, 2] += impulse
        horizontal = v[:, :2].norm(dim=-1).clamp_min(1e-12)
        v[:, :2] *= (1 - self.floor_friction * impulse / horizontal).clamp_min(0)[:, None]
