# hierarchical_rl_trading

`hierarchical_rl_trading` là dự án thử nghiệm Hierarchical Reinforcement Learning (HRL) cho giao dịch định lượng. Code hiện tại đã chuyển từ baseline heuristic sang pipeline RL thật gồm:

- Worker dùng DQN,
- Manager dùng PPO,
- môi trường giao dịch theo dõi vốn, PnL và vị thế,
- lưu checkpoint để đánh giá lại sau huấn luyện.

## 1. Dự án đang làm gì

Dự án mô phỏng một hệ giao dịch phân cấp:

- Manager chọn sub-goal ở mức vĩ mô,
- Worker biến sub-goal thành hành động cụ thể `Sell / Hold / Buy`,
- `TradingEnv` tính reward theo thay đổi equity để phục vụ huấn luyện RL.

Mục tiêu là so sánh chiến lược học được với baseline quy tắc và có số liệu thực nghiệm để đưa vào báo cáo.

## 2. Công nghệ sử dụng

- Python 3.12
- NumPy, Pandas
- yfinance để tải dữ liệu thị trường
- Gymnasium-compatible environment layer cho stable-baselines3
- stable-baselines3 cho DQN/PPO
- torch làm backend cho mô hình RL
- Matplotlib để vẽ biểu đồ đánh giá

## 3. Cấu trúc mã nguồn

- `envs/trading_env.py`: môi trường giao dịch chính, có equity/PnL/position tracking
- `rl_wrappers.py`: wrapper cho Worker DQN và Manager PPO
- `models/high_level_agent.py`: Manager, có thể load checkpoint PPO hoặc fallback heuristic
- `models/low_level_agent.py`: Worker, có thể load checkpoint DQN hoặc fallback heuristic
- `train.py`: huấn luyện Worker DQN và Manager PPO, lưu checkpoint
- `evaluate.py`: backtest/evaluate mô hình và lưu biểu đồ
- `utils/data_loader.py`: tải dữ liệu và tính chỉ báo
- `utils/data_processor.py`: bổ sung chỉ báo và scale feature
- `utils/metrics.py`: Sharpe Ratio, Max Drawdown, các metric đánh giá
- `report/`: nơi lưu biểu đồ kết quả
- `checkpoints/`: nơi lưu model đã train

## 4. Luồng dữ liệu và huấn luyện

### 4.1 Tiền xử lý dữ liệu

1. Tải dữ liệu OHLCV từ Yahoo Finance.
2. Tính các chỉ báo kỹ thuật: `EMA`, `RSI`, `MACD`, `ATR`.
3. Chuẩn hóa đặc trưng bằng z-score.
4. Nạp dữ liệu đã xử lý vào môi trường giao dịch.

### 4.2 Huấn luyện Worker và Manager

`train.py` chạy theo thứ tự:

1. Huấn luyện Worker bằng DQN trên `WorkerTradingEnv`.
2. Lưu checkpoint Worker vào `checkpoints/worker_dqn.zip`.
3. Nạp Worker đã train vào `ManagerTradingEnv`.
4. Huấn luyện Manager bằng PPO.
5. Lưu checkpoint Manager vào `checkpoints/manager_ppo.zip`.

Nếu dữ liệu thật không tải được, script tự tạo dữ liệu giả lập để vẫn chạy được demo và kiểm thử pipeline.

## 5. Thiết kế agent và môi trường

### 5.1 State

Mỗi quan sát hiện tại gồm 4 thành phần:

- `close`
- `RSI`
- `MACD`
- `ATR`

Trong `info`, môi trường còn trả về:

- `portfolio_value`
- `realized_pnl`
- `unrealized_pnl`
- `position`

### 5.2 Worker

Worker nhận trạng thái và sub-goal, sau đó chọn 1 trong 3 hành động:

- `0`: Sell
- `1`: Hold
- `2`: Buy

Worker ưu tiên dùng mô hình DQN đã train. Nếu chưa có checkpoint, nó sẽ quay về logic heuristic.

### 5.3 Manager

Manager sinh sub-goal ở không gian rời rạc 3 mức:

- bearish
- neutral
- bullish

Manager ưu tiên dùng PPO đã train. Nếu chưa có checkpoint, nó dùng quy tắc đơn giản dựa trên RSI và MACD.

### 5.4 Môi trường giao dịch

`TradingEnv` đã được cập nhật để phù hợp với RL:

- hỗ trợ `reset(seed, options)` và `step()` kiểu Gymnasium,
- theo dõi vị thế long/short/flat,
- tính reward theo thay đổi equity,
- lưu checkpoint và đánh giá thuận tiện hơn.

## 6. Đánh giá và kết quả

`evaluate.py` chạy backtest trên cùng pipeline dữ liệu, rồi tính:

- tổng reward,
- Sharpe Ratio,
- Max Drawdown,
- equity curve.

Biểu đồ được lưu tại `report/equity_curve.png`.

## 7. Cài đặt

```powershell
cd C:\Users\Lenovo\HRL-GDDL
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu cần cài lại riêng bộ RL:

```powershell
pip install torch stable-baselines3 gymnasium shimmy
```

## 8. Cách chạy

### 8.1 Huấn luyện mô hình (train.py)

Chạy lệnh sau trong terminal để bắt đầu huấn luyện Worker DQN và Manager PPO:

```powershell
python -m hierarchical_rl_trading.train
```

**Quá trình chạy:**

1. Tải dữ liệu BTC-USD từ Yahoo Finance (nếu không tải được, dùng dữ liệu giả lập).
2. Tính chỉ báo kỹ thuật và chuẩn hóa dữ liệu.
3. Huấn luyện Worker DQN trong ~5000 timesteps, in progress bar và learning stats.
4. Lưu checkpoint Worker vào `checkpoints/worker_dqn.zip`.
5. Huấn luyện Manager PPO trong ~3000 timesteps.
6. Lưu checkpoint Manager vào `checkpoints/manager_ppo.zip`.

**Output ví dụ:**

```
>>> Đang huấn luyện Worker DQN...
| rollout/ep_len_mean      | 500                        |
| rollout/ep_rew_mean      | -2.5                       |
| time/fps                 | 1200                       |
| train/learning_rate      | 0.001                      |
| train/loss               | 0.15                       |
...
>>> Đã lưu Worker DQN tại: C:\Users\Lenovo\HRL-GDDL\checkpoints\worker_dqn.zip

>>> Đang huấn luyện Manager PPO...
| rollout/ep_len_mean      | 800                        |
| rollout/ep_rew_mean      | 5.2                        |
| time/fps                 | 950                        |
| train/learning_rate      | 0.0003                     |
| train/loss               | 0.08                       |
...
>>> Đã lưu Manager PPO tại: C:\Users\Lenovo\HRL-GDDL\checkpoints\manager_ppo.zip
>>> Huấn luyện xong. Manager và Worker đã có checkpoint để evaluation.
```

### 8.2 Đánh giá mô hình (evaluate.py)

Sau khi huấn luyện xong, chạy lệnh để đánh giá:

```powershell
python -m hierarchical_rl_trading.evaluate
```

**Quá trình chạy:**

1. Tải lại dữ liệu giống như huấn luyện.
2. Load checkpoint Worker DQN và Manager PPO.
3. Chạy backtest toàn bộ chuỗi dữ liệu.
4. Tính Sharpe Ratio, Max Drawdown, tổng reward.
5. Vẽ biểu đồ equity curve và lưu vào `report/equity_curve.png`.

**Output ví dụ:**

```
>>> Đánh giá mô hình HRL
>>> Tổng reward: 45.23
>>> Sharpe Ratio: 1.0624
>>> Max Drawdown: -3.54%
>>> Equity cuối kỳ: 1045.23
>>> Đã lưu biểu đồ tại: C:\Users\Lenovo\HRL-GDDL\report\equity_curve.png
```

### 8.3 Cách sử dụng mô hình đã huấn luyện

Để sử dụng lại mô hình mà không cần huấn luyện lại:

```python
from hierarchical_rl_trading.models.high_level_agent import HighLevelAgent
from hierarchical_rl_trading.models.low_level_agent import LowLevelAgent
from hierarchical_rl_trading.envs.trading_env import TradingEnv

# Load checkpoint đã lưu
manager = HighLevelAgent(model_path='checkpoints/manager_ppo.zip')
worker = LowLevelAgent(model_path='checkpoints/worker_dqn.zip')

# Khởi tạo môi trường
env = TradingEnv(data_path=processed_data)

# Chạy giao dịch
observation, _ = env.reset()
terminated = truncated = False

while not (terminated or truncated):
    goal = manager.select_goal(observation)
    action = worker.select_action(observation, goal)
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"Step: {info['step']}, Portfolio: {info['portfolio_value']:.2f}")
```

## 9. Debug và Troubleshooting

### 9.1 Lỗi: "ModuleNotFoundError: No module named 'stable_baselines3'"

**Giải pháp:** Cài đặt stable-baselines3:

```powershell
pip install stable-baselines3 torch gymnasium
```

### 9.2 Lỗi: "Không tải được dữ liệu thật, dùng dữ liệu giả lập"

**Nguyên nhân:** Không có kết nối internet hoặc Yahoo Finance bị chặn.  
**Giải pháp:** Script sẽ tự động sinh dữ liệu giả lập để tiếp tục. Kết quả vẫn có ý nghĩa để kiểm thử pipeline.

### 9.3 Kiểm tra xem checkpoint đã được lưu không

```powershell
ls checkpoints/
```

Nếu thấy `worker_dqn.zip` và `manager_ppo.zip` thì huấn luyện thành công.

### 9.4 Kiểm tra xem biểu đồ đã được vẽ không

```powershell
ls report/
```

Nếu thấy `equity_curve.png` thì evaluation thành công.

## 10. Các tham số có thể điều chỉnh

Mở file `train.py` và sửa các tham số sau:

- **worker_timesteps**: số bước huấn luyện Worker (mặc định: 5000)
- **manager_timesteps**: số bước huấn luyện Manager (mặc định: 3000)
- **manager_horizon**: số bước mà Manager tạo sub-goal (mặc định: 8)
- **learning_rate**: tốc độ học (DQN: 1e-3, PPO: 3e-4)
- **batch_size**: kích thước batch (DQN: 64, PPO: 32)

## 9. Kết quả đầu ra

Sau khi chạy xong, thư mục dự án sẽ có:

- `checkpoints/worker_dqn.zip`
- `checkpoints/manager_ppo.zip`
- `report/equity_curve.png`

## 10. Ghi chú

- Code hiện đã đủ để mô tả một pipeline HRL hoàn chỉnh ở mức demo/đồ án.
- Nếu muốn tăng chất lượng thực nghiệm, bước tiếp theo là tăng `total_timesteps`, bổ sung logging, và so sánh thêm với baseline buy-and-hold hoặc heuristic thuần.


