from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces

from .envs.trading_env import TradingEnv
from .models.low_level_agent import LowLevelAgent


def _parse_step_result(result):
    if len(result) == 5:
        return result
    observation, reward, done, info = result
    return observation, reward, bool(done), False, info


def _heuristic_goal_from_observation(observation):
    rsi = float(observation[1])
    macd = float(observation[2])
    if rsi < 30 and macd > 0:
        return 2.0
    if rsi > 70 and macd < 0:
        return 0.0
    return 1.0


class WorkerTradingEnv(gym.Env):
    def __init__(self, base_env: TradingEnv | None = None):
        super().__init__()
        self.base_env = base_env or TradingEnv()
        self.action_space = self.base_env.action_space
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)

    def _augment(self, observation):
        goal = _heuristic_goal_from_observation(observation)
        return np.asarray(np.concatenate([np.asarray(observation, dtype=np.float32), np.array([goal], dtype=np.float32)]), dtype=np.float32)

    def reset(self, seed=None, options=None):
        observation, info = self.base_env.reset(seed=seed, options=options)
        return self._augment(observation), info

    def step(self, action):
        result = self.base_env.step(action)
        observation, reward, terminated, truncated, info = _parse_step_result(result)
        return self._augment(observation), reward, terminated, truncated, info


class ManagerTradingEnv(gym.Env):
    def __init__(self, base_env: TradingEnv | None = None, worker: LowLevelAgent | None = None, horizon: int = 8):
        super().__init__()
        self.base_env = base_env or TradingEnv()
        self.worker = worker or LowLevelAgent()
        self.horizon = max(1, int(horizon))
        self.action_space = spaces.Discrete(3)
        self.observation_space = self.base_env.observation_space

    def reset(self, seed=None, options=None):
        observation, info = self.base_env.reset(seed=seed, options=options)
        return observation, info

    def step(self, action):
        goal = float([-1.0, 0.0, 1.0][int(action)])
        accumulated_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        observation = self.base_env._get_observation()

        for _ in range(self.horizon):
            worker_action = self.worker.select_action(observation, goal)
            result = self.base_env.step(worker_action)
            observation, reward, terminated, truncated, info = _parse_step_result(result)
            accumulated_reward += reward
            if terminated or truncated:
                break

        info = dict(info)
        info['manager_goal'] = goal
        info['manager_horizon'] = self.horizon
        return observation, float(accumulated_reward), terminated, truncated, info


def checkpoints_dir() -> Path:
    path = Path(__file__).resolve().parent.parent / 'checkpoints'
    path.mkdir(parents=True, exist_ok=True)
    return path