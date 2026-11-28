"""Training curriculum for the shared gate race."""
from sim_env.race import RaceEnv, estimator_gate, state_from_truth


class GateEnv(RaceEnv):
    def __init__(self, course, simulator=None, *, truth_steps=2048, **kwargs):
        super().__init__(course, simulator, **kwargs)
        self.truth_steps = truth_steps
        self.total_steps = 0

    def reset(self, *, seed=None, options=None):
        noisy = self.total_steps >= self.truth_steps
        return super().reset(seed=seed, options=dict(randomize=noisy, mock=noisy))

    def step(self, action):
        result = super().step(action)
        self.total_steps += 1
        return result
