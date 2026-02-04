import sys
import pandas as pd
import argparse

from data_loader import get_universe_data
from features import build_features
from processing import get_splits, scale_features
from models import get_base_models, get_meta_learner
from stack import train_stacking_ensemble

def main(target_date):
    print("Initializing System...")
    t_df, m_df, p_dict = get_universe_data()
    full_df = build_features(t_df, m_df, p_dict)
    
    # Train Logic
    X_train, y_train, X_val, y_val, X_test, y_test = get_splits(full_df)
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    
    bases = get_base_models()
    meta = get_meta_learner()
    fitted_bases, trained_meta = train_stacking_ensemble(bases, meta, X_train_s, y_train, X_val_s, y_val)
    
    # --- FIX: Prediction Logic ---
    # We look for the date in the FULL dataframe (which includes the latest row)
    if target_date not in full_df.index:
        print(f"❌ Error: Date {target_date} not found in available data.")
        print(f"Available range: {full_df.index.min().date()} to {full_df.index.max().date()}")
        return

    # Extract the features for that specific day
    row_raw = full_df.loc[[target_date]].drop(columns=['r_next'], errors='ignore')
    
    # Scale it manually using the trained scaler
    row_scaled = pd.DataFrame(scaler.transform(row_raw), index=row_raw.index, columns=row_raw.columns)
    
    # Predict
    base_preds = pd.DataFrame(index=row_scaled.index)
    for name, model in fitted_bases.items():
        base_preds[name] = model.predict(row_scaled)
        
    r_hat = trained_meta.predict(base_preds)[0]
    
    current_price = full_df.loc[target_date, 'Adj Close']
    predicted_price = current_price * (1 + r_hat)
    
    decision = "BUY" if r_hat > 0.001 else "SELL" if r_hat < -0.001 else "HOLD"
    
    print("\n" + "="*30)
    print(f"🎯 PREDICTION REPORT FOR {target_date}")
    print("="*30)
    print(f"Ticker:          AAPL")
    print(f"Current Price:   ${current_price:.2f}")
    print(f"Predicted Ret:   {r_hat:.4%}")
    print(f"Predicted Price: ${predicted_price:.2f}")
    print(f"Decision:        {decision}")
    print("-" * 30)
    print("Top Drivers (Scaled Values):")
    drivers = row_scaled.iloc[0].abs().sort_values(ascending=False).head(3)
    for feature, val in drivers.items():
        print(f" - {feature}: {val:.4f}")
    print("="*30)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        date_str = sys.argv[1]
    else:
        date_str = "2026-02-02"
        
    main(date_str)