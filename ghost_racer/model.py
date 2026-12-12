"""Observation and deterministic RPYT actor shared by training and inference."""
import numpy as np
import torch
from torch import nn

from ghost_racer.pose_estimation.ekf import EKFState, Gate, _rot

OBSERVATION_SIZE = 20
ACTION_LOW = -np.ones(4, dtype=np.float32)
ACTION_HIGH = np.ones(4, dtype=np.float32)
HIDDEN = (64, 64, 64)


def euler(quaternion):
    """Roll, pitch and yaw from a body-to-world unit quaternion (w, x, y, z)."""
    w, x, y, z = quaternion
    return (
        np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
        np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def wrapped(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _gate_heading(rotation):
    """Horizontal heading; use the lateral axis when the normal is vertical."""
    north, east = rotation[:2, 0]
    if np.hypot(north, east) < 1e-10:
        return np.arctan2(-rotation[0, 1], rotation[1, 1])
    return np.arctan2(east, north)


def observation(state: EKFState, target: Gate, following: Gate, previous_action):
    """Vehicle position and velocity in gate axes (forward, right, down).

    Heading and lookahead retain their horizontal yaw-frame convention.

    Angular rates are body FRD. The last four entries are the last RPYT command.
    """
    roll, pitch, yaw = euler(state.orientation)
    gate_to_world = _rot(target.orientation)
    target_yaw = _gate_heading(gate_to_world)
    c, s = np.cos(target_yaw), np.sin(target_yaw)
    local = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    result = np.concatenate(
        (
            gate_to_world.T @ np.subtract(state.position, target.position),
            gate_to_world.T @ state.velocity,
            [roll, pitch, wrapped(yaw - target_yaw)],
            state.angular_velocity,
            local @ np.subtract(following.position, target.position),
            [wrapped(_gate_heading(_rot(following.orientation)) - target_yaw)],
            previous_action,
        )
    ).astype(np.float32)
    if result.shape != (OBSERVATION_SIZE,) or not np.isfinite(result).all():
        raise ValueError("Expected 20 finite observation values")
    return result


class Actor(nn.Module):
    """Deterministic 20-to-4 MLP with training-time normalization and RPYT scaling."""

    def __init__(self):
        super().__init__()
        layers = []
        size = OBSERVATION_SIZE
        for width in HIDDEN:
            layers.extend([nn.Linear(size, width), nn.Tanh()])
            size = width
        self.network = nn.Sequential(*layers, nn.Linear(size, 4))
        self.register_buffer("mean", torch.zeros(OBSERVATION_SIZE, dtype=torch.float64))
        self.register_buffer("std", torch.ones(OBSERVATION_SIZE, dtype=torch.float64))
        self.register_buffer("clip", torch.tensor(10.0, dtype=torch.float64))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        normalized = (values - self.mean) / self.std
        return self.network(normalized.clamp(-self.clip, self.clip).float()).clamp(-1.0, 1.0)

    @classmethod
    def from_ppo(cls, policy, normalizer):
        stats = normalizer.obs_rms
        actor = cls()
        actor.mean.copy_(torch.as_tensor(stats.mean))
        actor.std.copy_(torch.as_tensor(np.sqrt(stats.var + normalizer.epsilon)))
        actor.clip.fill_(normalizer.clip_obs)
        layers = nn.Sequential(*policy.mlp_extractor.policy_net, policy.action_net)
        actor.network.load_state_dict(layers.state_dict())
        return actor.eval()

    @classmethod
    def load(cls, path):
        actor = cls()
        actor.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return actor.eval()


def command(actor, state, target, following, previous_action, now, max_age):
    """Return deterministic RPYT, raising ValueError when the input is unusable."""
    if not state.is_valid or not 0 <= now - state.timestamp <= max_age:
        raise ValueError("Pose estimate is invalid or stale")
    values = observation(state, target, following, previous_action)
    with torch.inference_mode():
        action = actor(torch.from_numpy(values)).cpu().numpy()
    if action.shape != (4,) or not np.all((action >= ACTION_LOW) & (action <= ACTION_HIGH)):
        raise ValueError("Invalid actor command")
    return action
