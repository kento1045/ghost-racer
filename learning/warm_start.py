"""Initialize the PPO actor on synthetic gate-relative approaches before exploration."""
import numpy as np
import torch

from ghost_racer.model import OBSERVATION_SIZE


def approach_sticks(obs):
    """Nominal simulated approach in PPO's symmetric stick coordinates."""
    x, y, down, vx, vy, vd, roll, pitch, yaw = obs[:, :9].T
    # Aim through the plane so that arrival at the centre carries forward speed.
    # Approach turns at a speed the simulated rate controller can arrest.
    # Stay on the entry side until lateral and vertical errors have decreased.
    aim = 0.65 - (y.abs() + 0.4 * vy.abs() + down.abs()).clamp(max=2)
    forward_speed = (1.6 * (aim - x)).clamp(-1.1, 1.3)
    lateral_speed = (-1.6 * y).clamp(-1.2, 1.2)
    ax = (2.3 * (forward_speed - vx)).clamp(-3.5, 3.5)
    ay = (2.3 * (lateral_speed - vy)).clamp(-3.5, 3.5)
    right = ay * yaw.cos() - ax * yaw.sin()
    forward = ax * yaw.cos() + ay * yaw.sin()
    roll_stick = 1.4 * (right / 9.81 - roll)
    pitch_stick = 1.4 * (forward / 9.81 + pitch)
    throttle = 0.55 + 0.16 * down + 0.12 * vd
    return torch.stack((roll_stick, pitch_stick, -0.8 * yaw, 2 * throttle - 1), dim=1).clamp(-1, 1)


def initialize_approach(policy, normalizer, seed):
    rng = np.random.default_rng(seed)
    # Span approach positions, velocities and orientations in the observation's
    # gate frame. Include unrelated inputs so the actor learns to ignore them.
    span = [4, 3, 1, 3, 3, 2, 0.7, 0.7, np.pi, 3, 3, 3, 5, 5, 2, np.pi, 1, 1, 1, 0.5]
    samples = rng.uniform(-1, 1, (16384, OBSERVATION_SIZE)) * span
    # Include slow, nearly level approaches as well as large recovery errors.
    samples[:8192, :12] *= 0.35
    samples[:, -1] += 0.5
    normalizer.obs_rms.update(samples)
    obs = torch.from_numpy(normalizer.normalize_obs(samples))
    targets = approach_sticks(torch.from_numpy(samples).float())
    layers = torch.nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net)
    optimizer = torch.optim.Adam(layers.parameters(), lr=0.002)
    for _ in range(3200):
        indices = rng.integers(len(samples), size=256)
        predicted = layers(obs[indices])
        loss = torch.nn.functional.mse_loss(predicted, targets[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
