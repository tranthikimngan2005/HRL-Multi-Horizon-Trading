import pandas as pd
import numpy as np

class DataProcessor:
    def __init__(self, df):
        self.df = df.copy()
        
    def add_technical_indicators(self):
        """
        Tính toán các chỉ số kỹ thuật: EMA, RSI, MACD, ATR
        """
        df = self.df.copy()
        
        # 1. EMA (Exponential Moving Average)
        df['ema'] = df['close'].ewm(span=14, adjust=False).mean()
        
        # 2. RSI (Relative Strength Index)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-8) # Tránh chia cho 0
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 3. MACD (Moving Average Convergence Divergence)
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        
        # 4. ATR (Average True Range)
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=14).mean()
        
        # Xử lý các giá trị NaN sinh ra trong quá trình tính toán
        df = df.bfill().fillna(0)
        
        return df

    def scale_features(self, df):
        """
        Chuẩn hóa dữ liệu để đưa vào Reinforcement Learning Agent
        """
        features_to_scale = ['close', 'ema', 'rsi', 'macd', 'atr']
        scaled_df = df.copy()
        
        for feature in features_to_scale:
            mean = scaled_df[feature].mean()
            std = scaled_df[feature].std()
            # Tránh chia cho 0
            scaled_df[feature] = (scaled_df[feature] - mean) / (std + 1e-8)
            
        return scaled_df

# --- Ví dụ sử dụng ---
if __name__ == "__main__":
    # Dữ liệu giả lập
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'open': np.random.uniform(100, 200, 100),
        'high': np.random.uniform(200, 220, 100),
        'low': np.random.uniform(90, 100, 100),
        'close': np.random.uniform(100, 200, 100),
        'volume': np.random.uniform(1000, 5000, 100)
    })
    
    processor = DataProcessor(sample_data)
    processed_df = processor.add_technical_indicators()
    scaled_df = processor.scale_features(processed_df)
    
    print("Dữ liệu sau khi xử lý:")
    print(scaled_df[['close', 'rsi', 'macd', 'atr']].head())