import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO


class DroneEnv(gym.Env):
    """ドローンの観測・制御・物理・報酬を簡略化した環境。"""

    def __init__(self):
        super().__init__()

        # 観測空間：位置、速度、ゲートまでの距離
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3,),
            dtype=np.float32,
        )

        # 行動空間：加速度（簡略化）
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.dt = 0.01
        self.gate_position = 10.0

    def reset(self, seed=None, options=None):
        """Reset（環境リセット）"""
        super().reset(seed=seed)

        self.position = 0.0
        self.velocity = 0.0
        self.acceleration = 0.0
        self.step_count = 0

        return self.get_observation(), {}

    def step(self, action):
        """1ステップの環境処理。Actor・Criticの推論はSB3が担当。"""

        # 4. Action（行動反映）
        self.apply_action(action)

        # 5. Physics Simulation（物理シミュレーション）
        self.update_physics()

        # 6. Next Observation（次状態の観測）
        observation = self.get_observation()

        # 7. Reward（報酬計算）
        reward = self.calculate_reward()

        # 8. Episode Termination（エピソード終了判定）
        self.step_count += 1
        terminated = self.position >= self.gate_position
        truncated = self.step_count >= 3000

        # SB3が経験保存と必要に応じた環境リセットを担当する。
        return observation, reward, terminated, truncated, {}

    def get_observation(self):
        """Observation（観測）"""
        return np.array(
            [
                self.position,
                self.velocity,
                self.gate_position - self.position,
            ],
            dtype=np.float32,
        )

    def apply_action(self, action):
        """Action（行動反映）：モック"""
        self.acceleration = float(action[0])

    def update_physics(self):
        """Physics Simulation（物理シミュレーション）：モック"""
        self.velocity += self.acceleration * self.dt
        self.position += self.velocity * self.dt

    def calculate_reward(self):
        """Reward（報酬計算）：モック"""
        return self.velocity * self.dt


def main():
    env = DroneEnv()

    model = PPO(
        policy="MlpPolicy",
        env=env,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        learning_rate=0.0003,
        verbose=1,
    )

    try:
        model.learn(total_timesteps=1_000_000)
        model.save("final_model")
    finally:
        env.close()


if __name__ == "__main__":
    main()
