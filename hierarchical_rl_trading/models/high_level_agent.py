from __future__ import annotations

from pathlib import Path

import numpy as np


class HighLevelAgent:
    def __init__(self, method: str = 'PPO', model_path: str | None = None):
        self.method = method
        self.model_path = Path(model_path) if model_path else Path(__file__).resolve().parent.parent / 'checkpoints' / 'manager_ppo.zip'
        self.sb3_model = None
        self._try_load_model()

    def _try_load_model(self):
        try:
            from stable_baselines3 import PPO

            if self.model_path.exists():
                self.sb3_model = PPO.load(str(self.model_path))
        except Exception:
            self.sb3_model = None

    def select_goal(self, state):
        if self.sb3_model is not None:
            try:
                observation = np.asarray(state, dtype=np.float32)
                action, _ = self.sb3_model.predict(observation, deterministic=True)
                return float([-1.0, 0.0, 1.0][int(action)])
            except Exception:
                pass

        rsi = float(state[1])
        macd = float(state[2])

        if rsi < 30 and macd > 0:
            return 1.0
        if rsi > 70 and macd < 0:
            return -1.0
        return 0.0

    def update(self, state, goal, reward):
        return None