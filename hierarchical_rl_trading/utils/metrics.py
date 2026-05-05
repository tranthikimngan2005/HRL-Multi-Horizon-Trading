import numpy as np

def calculate_accuracy(predictions, actual_directions):
    """
    Tính toán tỷ lệ dự đoán đúng hướng (Accuracy).
    """
    correct = np.sum(predictions == actual_directions)
    return (correct / len(predictions)) * 100

def calculate_rmse(predictions, targets):
    """
    Tính toán sai số bình phương trung bình gốc (RMSE).
    """
    return np.sqrt(np.mean((predictions - targets) ** 2))

def calculate_sharpe_ratio(returns, risk_free_rate=0.01):
    """
    Tính toán tỷ số Sharpe Ratio.
    """
    if len(returns) == 0:
        return 0
    return (np.mean(returns) - risk_free_rate) / (np.std(returns) + 1e-8)


def calculate_max_drawdown(equity_curve):
    """Return max drawdown as a negative percentage value."""
    if len(equity_curve) == 0:
        return 0.0
    equity = np.asarray(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(equity)
    drawdowns = (equity - peaks) / (peaks + 1e-8)
    return float(np.min(drawdowns) * 100.0)