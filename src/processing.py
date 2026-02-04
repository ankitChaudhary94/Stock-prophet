import pandas as pd
from sklearn.preprocessing import StandardScaler

def get_splits(df):
    """
    Dynamic Splits with safety check for NaN targets.
    """
    df = df.sort_index()
    
    # --- NEW: Remove rows where target is NaN for TRAINING ---
    # We keep a copy of the full df elsewhere if needed, 
    # but for splits, we strictly need valid targets.
    valid_df = df.dropna(subset=['r_next'])
    
    n = len(valid_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.90)
    
    X = valid_df.drop(columns=['r_next'], errors='ignore')
    y = valid_df['r_next']
    
    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]
    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]
    
    print(f"Dynamic Splits (Valid Targets Only):")
    print(f"Train: {X_train.index.min().date()} to {X_train.index.max().date()}")
    print(f"Test:  {X_test.index.min().date()}  to {X_test.index.max().date()}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def scale_features(X_train, X_val, X_test):
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), index=X_train.index, columns=X_train.columns)
    X_val_scaled   = pd.DataFrame(scaler.transform(X_val),   index=X_val.index,   columns=X_val.columns)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test),  index=X_test.index,  columns=X_test.columns)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler