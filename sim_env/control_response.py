"""RPYT commands in RC units. Body axes are forward, left, up."""
import torch


def action_to_rc(action: torch.Tensor) -> torch.Tensor:
    """Map all four policy channels, including throttle, from [-1, 1]."""
    if action.shape[-1:] != (4,):
        raise ValueError("Expected four RPYT channels")
    return 1500 + 500 * action.clamp(-1, 1)


class ControlResponse:
    """Provisional stick curves. RotorPy handles rate feedback and motor lag."""

    def __init__(self, expo, max_rate, max_thrust, exponent, rate_error_limit):
        self.expo = expo
        # Positive yaw stick turns right, i.e. negative FLU angular velocity.
        self.rates = max_rate.deg2rad() * max_rate.new_tensor([1, 1, -1])
        self.max_thrust = max_thrust
        self.exponent = exponent
        self.rate_error_limit = rate_error_limit

    def __call__(self, rc, body_rates):
        sticks = (rc[:, :3] - 1500) / 500
        throttle = (rc[:, 3:] - 1000) / 1000
        rates = ((1 - self.expo) * sticks + self.expo * sticks**3) * self.rates
        # Bound the acceleration requested of RotorPy's rate P controller.
        # Otherwise a saturated yaw command can generate takeoff thrust at idle.
        limit = self.rate_error_limit
        rates = body_rates + (rates - body_rates).clamp(-limit, limit)
        return {"cmd_w": rates, "cmd_thrust": self.max_thrust * throttle**self.exponent}
