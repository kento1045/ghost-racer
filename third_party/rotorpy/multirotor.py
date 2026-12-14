"""RotorPy 3.0.0, rotorpy/vehicles/multirotor.py (MIT, see LICENSE).
Source wheel SHA256 baf5504763c5acac227582f90b09847a131d386a435cf496f2bc92c09a7b1884.

Local BatchedMultirotor subset: cmd_ctbr, aero on, zero motor noise, shared
X quad parameters with diagonal inertia. Full-batch operations use the input
dtype/device. Cross products replace hat maps. Inline the fixed-step 3/8 RK4
used by torchdiffeq to avoid device synchronization in the integration loop.
"""
import torch


def quat_dot_torch(quat, omega):
    """
    Parameters:
        quat, (...,[i,j,k,w])
        omega, angular velocity of body in body axes: (...,3)

    Returns
        duat_dot, (...,[i,j,k,w])

    """
    b = quat.shape[0]
    # Adapted from "Quaternions And Dynamics" by Basile Graf.
    (q0, q1, q2, q3) = (quat[...,0], quat[...,1], quat[...,2], quat[...,3])
    G = torch.stack([q3, q2, -q1, -q0,
                     -q2, q3, q0, -q1,
                     q1, -q0, q3, -q2], dim=1).view((b, 3, 4))

    quat_dot = 0.5 * torch.transpose(G, 1,2) @ omega.unsqueeze(-1)
    # Augment to maintain unit quaternion.
    quat_err = torch.sum(quat**2, dim=-1) - 1
    quat_err_grad = 2 * quat
    quat_dot = quat_dot.squeeze(-1) - quat_err.unsqueeze(-1) * quat_err_grad
    return quat_dot


def rotate(q, v, inverse=False):
    """Apply the XYZW quaternion matrix (or transpose), including RK stages."""
    xyz, scalar = q[:, :3], q[:, 3:]
    uv = torch.linalg.cross(xyz, v)
    return ((q * q).sum(-1, keepdim=True) * v
            + 2 * (torch.linalg.cross(xyz, uv) + (-scalar if inverse else scalar) * uv))


class BatchedMultirotorParams:
    def __init__(self, *, mass, gravity, wheelbase, inertia, rotor_speed_max,
                 max_thrust, torque_thrust_ratio, tau_m, k_w, drag, rotor_drag,
                 k_flap, k_h, device, dtype):
        def tensor(value):
            return torch.tensor(value, device=device, dtype=dtype)

        self.mass = mass
        self.weight = tensor([0, 0, -mass * gravity])
        self.inertia = tensor(inertia)
        self.inv_inertia = self.inertia.reciprocal()
        self.rotor_speed_max = rotor_speed_max
        self.k_eta = max_thrust / (4 * rotor_speed_max**2)
        self.k_m = self.k_eta * torque_thrust_ratio
        self.tau_m = tau_m
        self.k_w = tensor(k_w)
        self.drag = tensor(drag)
        self.rotor_drag = tensor(rotor_drag)
        self.k_flap = k_flap
        self.k_h = k_h
        self.e3 = tensor([0, 0, 1])
        a = wheelbase / (2 * 2**0.5)
        self.rotor_geometry = tensor([[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0]])
        self.rotor_dir = tensor([1, -1, 1, -1])
        # Analytic inverse of RotorPy's [1; y; -x; k * direction] allocator.
        # Avoid a device-specific matrix inverse and preserve exact symmetry.
        self.TM_to_f = torch.stack((torch.ones_like(self.rotor_dir),
                                    self.rotor_geometry[:, 1] / a**2,
                                    -self.rotor_geometry[:, 0] / a**2,
                                    self.rotor_dir / torque_thrust_ratio)) / 4


class BatchedMultirotor:
    control_abstraction = "cmd_ctbr"

    def __init__(self, batched_params):
        self.params = batched_params

    def get_cmd_motor_speeds(self, state, control):
        p = self.params
        w_err = state['w'] - control['cmd_w']
        wdot_cmd = -p.k_w * w_err
        cmd_moment = p.inertia * wdot_cmd
        TM = torch.cat([control['cmd_thrust'], cmd_moment], dim=-1)
        cmd_rotor_thrusts = TM @ p.TM_to_f
        return (cmd_rotor_thrusts / p.k_eta).clamp_min(0).sqrt().clamp_max(p.rotor_speed_max)

    def compute_body_wrench(self, body_rates, rotor_speeds, body_airspeed_vector):
        """RotorPy body wrench with rotor vectors ordered (batch, rotor, xyz)."""
        p = self.params
        geometry = p.rotor_geometry.unsqueeze(0)
        local_airspeeds = body_airspeed_vector[:, None, :] + torch.linalg.cross(
            body_rates[:, None, :], geometry)
        speeds = rotor_speeds.unsqueeze(-1)
        speed_sq = speeds.square()
        lift = p.k_h * local_airspeeds[:, :, :2].square().sum(-1, keepdim=True)
        T = (p.k_eta * speed_sq + lift) * p.e3
        D = -body_airspeed_vector.norm(dim=-1, keepdim=True) * p.drag * body_airspeed_vector
        H = -speeds * p.rotor_drag * local_airspeeds
        M_flap = -p.k_flap * speeds * torch.linalg.cross(local_airspeeds, p.e3.view(1, 1, 3))
        M_force = torch.linalg.cross(geometry, T + H)
        M_yaw = p.rotor_dir[:, None] * p.k_m * speed_sq * p.e3
        FtotB = (T + H).sum(dim=1) + D
        MtotB = (M_force + M_yaw + M_flap).sum(dim=1)
        return FtotB, MtotB

    def _s_dot_fn(self, s, cmd_rotor_speeds):
        p = self.params
        _, v, q, w, wind, rotor_speeds = s.split((3, 3, 4, 3, 3, 4), dim=1)
        rotor_accel = (cmd_rotor_speeds - rotor_speeds) / p.tau_m
        q_dot = quat_dot_torch(q, w)
        body_airspeed_vector = rotate(q, v - wind, inverse=True)
        FtotB, MtotB = self.compute_body_wrench(w, rotor_speeds, body_airspeed_vector)
        v_dot = (p.weight + rotate(q, FtotB)) / p.mass
        w_dot = p.inv_inertia * (MtotB - torch.linalg.cross(w, p.inertia * w))
        return torch.cat((v, v_dot, q_dot, w_dot, torch.zeros_like(wind), rotor_accel), dim=1), FtotB

    def step(self, state, control, t_step):
        cmd_rotor_speeds = self.get_cmd_motor_speeds(state, control)

        def derivative(s):
            return self._s_dot_fn(s, cmd_rotor_speeds)

        keys = ('x', 'v', 'q', 'w', 'wind', 'rotor_speeds')
        s = torch.cat([state[key] for key in keys], dim=1)
        k1, _ = derivative(s)
        k2, _ = derivative(s + t_step * k1 / 3)
        k3, _ = derivative(s + t_step * (k2 - k1 / 3))
        k4, force = derivative(s + t_step * (k1 - k2 + k3))
        s = s + (t_step / 8) * (k1 + 3 * (k2 + k3) + k4)
        state = dict(zip(keys, s.split((3, 3, 4, 3, 3, 4), dim=1)))
        state['q'] = torch.nn.functional.normalize(state['q'], dim=-1)
        state['rotor_speeds'] = state['rotor_speeds'].clamp(0, self.params.rotor_speed_max)
        self.body_accel_z = force[:, 2] / self.params.mass
        return state
