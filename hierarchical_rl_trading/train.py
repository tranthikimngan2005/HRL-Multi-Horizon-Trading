from __future__ import annotations

from pathlib import Path

from .envs.trading_env import TradingEnv
from .models.high_level_agent import HighLevelAgent
from .models.low_level_agent import LowLevelAgent
from .rl_wrappers import ManagerTradingEnv, WorkerTradingEnv, checkpoints_dir
from .utils.data_loader import download_and_process_data
from .utils.data_processor import DataProcessor
import numpy as np
import pandas as pd


def _build_dataset():
    try:
        df = download_and_process_data(ticker='BTC-USD', period='1y', interval='1h')
    except Exception as error:
        print(f'>>> Không tải được dữ liệu thật, dùng dữ liệu giả lập: {error}')
        rng = np.random.default_rng(42)
        rows = 1000
        base = np.linspace(100, 140, rows) + rng.normal(0, 2, rows)
        df = pd.DataFrame({
            'open': base + rng.normal(0, 1, rows),
            'high': base + np.abs(rng.normal(0, 2, rows)),
            'low': base - np.abs(rng.normal(0, 2, rows)),
            'close': base + rng.normal(0, 1, rows),
            'volume': rng.integers(1000, 5000, rows),
        })
    processor = DataProcessor(df)
    processed_df = processor.add_technical_indicators()
    return processor.scale_features(processed_df)


def train(worker_timesteps=5000, manager_timesteps=3000, manager_horizon=8):
    scaled_df = _build_dataset()
    checkpoints = checkpoints_dir()

    base_worker_env = TradingEnv(data_path=scaled_df)
    worker_env = WorkerTradingEnv(base_env=base_worker_env)

    worker_checkpoint = checkpoints / 'worker_dqn'
    manager_checkpoint = checkpoints / 'manager_ppo'

    try:
        from stable_baselines3 import DQN, PPO

        print('>>> Đang huấn luyện Worker DQN...')
        worker_model = DQN(
            'MlpPolicy',
            worker_env,
            verbose=1,
            learning_rate=1e-3,
            buffer_size=50_000,
            learning_starts=500,
            batch_size=64,
            gamma=0.99,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            target_update_interval=250,
            train_freq=4,
        )
        worker_model.learn(total_timesteps=int(worker_timesteps))
        worker_model.save(str(worker_checkpoint))
        print(f'>>> Đã lưu Worker DQN tại: {worker_checkpoint}.zip')

        worker_agent = LowLevelAgent(model_path=str(worker_checkpoint) + '.zip')
        manager_env = ManagerTradingEnv(base_env=TradingEnv(data_path=scaled_df), worker=worker_agent, horizon=manager_horizon)

        print('>>> Đang huấn luyện Manager PPO...')
        manager_model = PPO(
            'MlpPolicy',
            manager_env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=64,
            batch_size=32,
            gamma=0.95,
            clip_range=0.2,
        )
        manager_model.learn(total_timesteps=int(manager_timesteps))
        manager_model.save(str(manager_checkpoint))
        print(f'>>> Đã lưu Manager PPO tại: {manager_checkpoint}.zip')

        high_agent = HighLevelAgent(model_path=str(manager_checkpoint) + '.zip')
        print('>>> Huấn luyện xong. Manager và Worker đã có checkpoint để evaluation.')
        return high_agent, worker_agent

    except Exception as error:
        print('>>> Không thể chạy SB3, chuyển sang baseline heuristic.')
        print(f'>>> Lỗi: {error}')

        env = TradingEnv(data_path=scaled_df)
        high_agent = HighLevelAgent(method='PPO')
        low_agent = LowLevelAgent(method='DQN')

        observation, _ = env.reset()
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            goal = high_agent.select_goal(observation)
            action = low_agent.select_action(observation, goal)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

        print(f'>>> Baseline hoàn tất, tổng reward: {total_reward:.2f}')
        return high_agent, low_agent


if __name__ == '__main__':
    train()