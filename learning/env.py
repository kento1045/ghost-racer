"""Training curriculum for the shared gate race."""
from dataclasses import asdict
from math import isfinite

from learning.config import DelayConfig
from sim_env.race import RaceEnv, estimator_gate, state_from_truth


class GateEnv(RaceEnv):
    def __init__(self, course, simulator=None, *, truth_steps=2048, sensor_delays=None, **kwargs):
        delays = asdict(DelayConfig())
        if sensor_delays is not None:
            delays.update(sensor_delays)
        if any(not isfinite(ms) or ms <= 0 for ms in delays.values()):
            raise ValueError("学習時の遅延はすべて正の有限値で指定してください")
        super().__init__(course, simulator, sensor_delays=delays, **kwargs)
        self.truth_steps = truth_steps
        self.total_steps = 0

    def reset(self, *, seed=None, options=None):
        noisy = self.total_steps >= self.truth_steps
        return super().reset(seed=seed, options=dict(randomize=noisy))

    def step(self, action):
        result = super().step(action)
        self.total_steps += 1
        return result
