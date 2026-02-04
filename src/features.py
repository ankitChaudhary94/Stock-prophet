import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def calculate_returns(df, col='Adj Close'):
    return df[col].pct_change()

def compute_own_features(df):
    df = df.copy()
    df['r_t'] = calculate_returns(df)
    df['r_next'] = df['r_t'].shift(-1) # This creates NaN for the last day
    
    for lag in range(1, 6):
        df[f'r_lag_{lag}'] = df['r_t'].shift(lag)
        
    for window in [5, 20, 63]:
        df[f'vol_{window}'] = df['r_t'].rolling(window=window).std()
        df[f'ma_{window}'] = df['r_t'].rolling(window=window).mean()
        
    df['hl_range'] = (df['High'] - df['Low']) / df['Close']
    roll_hl = df['hl_range'].rolling(20)
    df['hl_z'] = (df['hl_range'] - roll_hl.mean()) / roll_hl.std()
    
    for window in [5, 20, 63]:
        sma = df['Adj Close'].rolling(window).mean()
        df[f'sma_gap_{window}'] = (df['Adj Close'] - sma) / sma

    df['log_vol'] = np.log(df['Volume'] + 1)
    vol_mean = df['log_vol'].rolling(21).mean()
    vol_std = df['log_vol'].rolling(21).std()
    df['vol_z'] = (df['log_vol'] - vol_mean) / vol_std
    
    return df

def compute_market_features(target_df, market_df):
    mkt_ret = calculate_returns(market_df)
    mkt_ret = mkt_ret.reindex(target_df.index)
    target_df['r_mkt_t'] = mkt_ret
    target_df['r_mkt_lag_1'] = target_df['r_mkt_t'].shift(1)
    target_df['mkt_vol_20'] = target_df['r_mkt_t'].rolling(20).std()
    return target_df

def compute_sector_features(target_df, peer_dfs):
    peer_returns = pd.DataFrame(index=target_df.index)
    for ticker, df in peer_dfs.items():
        peer_returns[ticker] = calculate_returns(df)
    target_df['r_sec_t'] = peer_returns.mean(axis=1)
    target_df['r_sec_lag_1'] = target_df['r_sec_t'].shift(1)
    target_df['sec_vol_20'] = target_df['r_sec_t'].rolling(20).std()
    return target_df

def compute_expanding_betas(df, min_window=63):
    print("Calculating Expanding OLS Betas (this may take a moment)...")
    beta_mkt_list = []
    beta_sec_list = []
    residual_list = []
    
    valid_data = df[['r_t', 'r_mkt_t', 'r_sec_t']].dropna()
    
    for i in range(len(valid_data)):
        if i < min_window:
            beta_mkt_list.append(np.nan)
            beta_sec_list.append(np.nan)
            residual_list.append(np.nan)
            continue
            
        window_data = valid_data.iloc[:i+1]
        X = window_data[['r_mkt_t', 'r_sec_t']].values
        y = window_data['r_t'].values
        
        model = LinearRegression().fit(X, y)
        beta_mkt_list.append(model.coef_[0])
        beta_sec_list.append(model.coef_[1])
        
        current_X = X[-1].reshape(1, -1)
        pred_current = model.predict(current_X)[0]
        residual_list.append(y[-1] - pred_current)

    valid_data['beta_mkt'] = beta_mkt_list
    valid_data['beta_sec'] = beta_sec_list
    valid_data['idio_resid'] = residual_list
    
    df = df.join(valid_data[['beta_mkt', 'beta_sec', 'idio_resid']], how='left')
    return df

def build_features(target_df, market_df, peer_dfs):
    print("Generating Own Features...")
    df = compute_own_features(target_df)
    print("Generating Market Features...")
    df = compute_market_features(df, market_df)
    print("Generating Sector Features...")
    df = compute_sector_features(df, peer_dfs)
    df = compute_expanding_betas(df)
    
    # --- UPDATED LOGIC ---
    # Only drop rows where INPUT FEATURES are missing (warm-up period)
    # We explicitly allow 'r_next' (target) to be NaN for the last row
    feature_cols = [c for c in df.columns if c != 'r_next']
    df = df.dropna(subset=feature_cols)
    
    return df