from __future__ import annotations

from pathlib import Path

import numpy as np


class LowLevelAgent:
    def __init__(self, method: str = 'DQN', model_path: str | None = None):
        self.method = method
        self.model_path = Path(model_path) if model_path else Path(__file__).resolve().parent.parent / 'checkpoints' / 'worker_dqn.zip'
        self.sb3_model = None
        self._try_load_model()

    def _try_load_model(self):
        try:
            from stable_baselines3 import DQN

            if self.model_path.exists():
                self.sb3_model = DQN.load(str(self.model_path))
        except Exception:
            self.sb3_model = None

    def select_action(self, state, goal):
        if self.sb3_model is not None:
            try:
                observation = np.asarray(state, dtype=np.float32)
                action, _ = self.sb3_model.predict(observation, deterministic=True)
                return int(action)
            except Exception:
                pass

        if goal > 0.5:
            return 2
        if goal < -0.5:
            return 0
        return 1 if float(state[0]) >= 0 else 2

    def act(self, observation, task):
        return self.select_action(observation, task)

    def update(self, state, action, reward):
        return None