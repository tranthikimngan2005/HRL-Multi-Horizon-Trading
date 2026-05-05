import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - fallback for older environments
    import gym
    from gym import spaces


class TradingEnv(gym.Env):
    def __init__(self, data_path=None, initial_capital=100.0, transaction_cost=0.0):
        super().__init__()

        if isinstance(data_path, pd.DataFrame):
            self.df = data_path.reset_index(drop=True)
        else:
            self.df = pd.DataFrame({
                'close': np.random.uniform(100, 300, 500),
                'rsi': np.random.uniform(20, 80, 500),
                'macd': np.random.uniform(-5, 5, 500),
                'atr': np.random.uniform(1, 10, 500)
            })

        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)

        self.current_step = 0
        self.max_steps = len(self.df) - 1
        self.position = 0
        self.entry_price = None
        self.portfolio_value = self.initial_capital
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.prev_equity = self.initial_capital

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.position = 0
        self.entry_price = None
        self.portfolio_value = self.initial_capital
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.prev_equity = self.initial_capital
        observation = self._get_observation()
        info = self._build_info()
        return observation, info

    def _get_observation(self):
        row = self.df.iloc[self.current_step]
        return np.array([row['close'], row['rsi'], row['macd'], row['atr']], dtype=np.float32)

    def _current_price(self):
        return float(self.df.iloc[self.current_step]['close'])

    def _update_unrealized(self, price):
        if self.position == 1 and self.entry_price is not None:
            self.unrealized_pnl = price - self.entry_price
        elif self.position == -1 and self.entry_price is not None:
            self.unrealized_pnl = self.entry_price - price
        else:
            self.unrealized_pnl = 0.0

    def _current_equity(self):
        return float(self.portfolio_value + self.unrealized_pnl)

    def _build_info(self):
        return {
            'portfolio_value': float(self._current_equity()),
            'realized_pnl': float(self.realized_pnl),
            'unrealized_pnl': float(self.unrealized_pnl),
            'position': int(self.position),
            'step': int(self.current_step),
        }

    def step(self, action):
        current_price = self._current_price()
        current_equity_before = self._current_equity()

        if action == 2:
            if self.position == 0:
                self.position = 1
                self.entry_price = current_price
                self.portfolio_value -= self.transaction_cost
            elif self.position == -1:
                pnl = self.entry_price - current_price
                self.realized_pnl += pnl
                self.portfolio_value += pnl - self.transaction_cost
                self.position = 0
                self.entry_price = None

        elif action == 0:
            if self.position == 0:
                self.position = -1
                self.entry_price = current_price
                self.portfolio_value -= self.transaction_cost
            elif self.position == 1:
                pnl = current_price - self.entry_price
                self.realized_pnl += pnl
                self.portfolio_value += pnl - self.transaction_cost
                self.position = 0
                self.entry_price = None

        self.current_step = min(self.current_step + 1, self.max_steps)
        next_price = self._current_price()
        self._update_unrealized(next_price)
        current_equity_after = self._current_equity()

        # Reward follows equity change so RL has a direct trading objective.
        reward = current_equity_after - current_equity_before
        self.prev_equity = current_equity_after

        terminated = self.current_step >= self.max_steps
        truncated = False
        observation = self._get_observation()
        info = self._build_info()
        return observation, float(reward), terminated, truncated, info