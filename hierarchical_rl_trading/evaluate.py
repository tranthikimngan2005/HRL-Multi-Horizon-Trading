from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .envs.trading_env import TradingEnv
from .models.high_level_agent import HighLevelAgent
from .models.low_level_agent import LowLevelAgent
from .utils.data_loader import download_and_process_data
from .utils.data_processor import DataProcessor
from .utils.metrics import calculate_max_drawdown, calculate_sharpe_ratio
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


def _run_episode(env, high_agent, low_agent):
    observation, _ = env.reset()
    terminated = truncated = False
    rewards = []
    equities = [env.initial_capital]

    while not (terminated or truncated):
        goal = high_agent.select_goal(observation)
        action = low_agent.select_action(observation, goal)
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        equities.append(float(info['portfolio_value']))

    return np.asarray(rewards, dtype=float), np.asarray(equities, dtype=float)


def evaluate():
    scaled_df = _build_dataset()
    report_dir = Path(__file__).resolve().parent.parent / 'report'
    report_dir.mkdir(parents=True, exist_ok=True)

    env = TradingEnv(data_path=scaled_df)
    heuristic_high = HighLevelAgent(method='PPO')
    heuristic_low = LowLevelAgent(method='DQN')

    rewards, equities = _run_episode(env, heuristic_high, heuristic_low)
    sharpe = calculate_sharpe_ratio(rewards)
    max_drawdown = calculate_max_drawdown(equities)

    print('>>> Đánh giá mô hình HRL')
    print(f'>>> Tổng reward: {rewards.sum():.2f}')
    print(f'>>> Sharpe Ratio: {sharpe:.4f}')
    print(f'>>> Max Drawdown: {max_drawdown:.2f}%')
    print(f'>>> Equity cuối kỳ: {equities[-1]:.2f}')

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(equities, label='Equity Curve', color='#2E86AB')
    ax.set_title('Đường cong vốn của chiến lược HRL')
    ax.set_xlabel('Bước thời gian')
    ax.set_ylabel('Giá trị vốn')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    output_path = report_dir / 'equity_curve.png'
    plt.savefig(output_path, dpi=150)
    print(f'>>> Đã lưu biểu đồ tại: {output_path}')


if __name__ == '__main__':
    evaluate()