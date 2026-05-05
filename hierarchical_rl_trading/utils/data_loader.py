import yfinance as yf
import pandas as pd
import numpy as np

def download_and_process_data(ticker='BTC-USD', period='1y', interval='1h'):
    print(f">>> Đang tải dữ liệu {ticker} từ Yahoo Finance...")
    # Tải dữ liệu từ Yahoo Finance
    df = yf.download(tickers=ticker, period=period, interval=interval)
    
    if df.empty:
        raise ValueError("Không thể tải được dữ liệu, vui lòng kiểm tra lại kết nối mạng hoặc mã chứng khoán/tiền ảo.")
    
    # yfinance mới có thể trả về MultiIndex, cần flatten trước khi chuẩn hóa tên cột.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]).lower() for col in df.columns]
    else:
        df.columns = [str(col).lower() for col in df.columns]
    
    # Tính toán các chỉ số kỹ thuật
    df['ema'] = df['close'].ewm(span=14, adjust=False).mean()
    
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-8)
    df['rsi'] = 100 - (100 / (1 + rs))
    
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=14).mean()
    
    # Làm sạch các giá trị thiếu (NaN)
    df = df.ffill().bfill().fillna(0)
    
    return df

# Test thử khi chạy riêng file này
if __name__ == "__main__":
    data = download_and_process_data()
    print(data[['close', 'rsi', 'macd', 'atr']].head())