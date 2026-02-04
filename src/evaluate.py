import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Calculates MAE, RMSE, and Sign Accuracy.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Sign Accuracy: How often did we get the direction right?
    # We use np.sign() -> 1.0 (up), -1.0 (down), 0.0 (flat)
    correct_signs = (np.sign(y_pred) == np.sign(y_true))
    sign_acc = np.mean(correct_signs)
    
    print(f"{model_name:15} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | Sign Acc: {sign_acc:.2%}")
    return {"MAE": mae, "RMSE": rmse, "SignAcc": sign_acc}

def generate_predictions(fitted_bases, meta_learner, X_test, y_test, scaler):
    """
    Generates final predictions and saves them to CSV.
    """
    print(f"\n--- Evaluation Results (Test Set: {len(y_test)} days) ---")
    print(f"{'Model':15} | {'MAE':<10} | {'RMSE':<10} | {'Sign Acc':<10}")
    print("-" * 55)
    
    # 1. Evaluate Base Models
    base_preds = pd.DataFrame(index=X_test.index)
    
    for name, model in fitted_bases.items():
        preds = model.predict(X_test)
        base_preds[name] = preds
        evaluate_model(y_test, preds, name)
        
    # 2. Evaluate Ensemble
    ensemble_preds = meta_learner.predict(base_preds)
    evaluate_model(y_test, ensemble_preds, "Ensemble")
    
    # 3. Save Results CSV
    results_df = pd.DataFrame({
        "Actual_Return": y_test,
        "Pred_Return": ensemble_preds,
        # Determine Trade Decision (Thresholds are examples)
        "Decision": ["Buy" if p > 0.001 else "Sell" if p < -0.001 else "Hold" for p in ensemble_preds]
    }, index=X_test.index)
    
    save_path = "test_predictions.csv"
    results_df.to_csv(save_path)
    print(f"\n✅ Predictions saved to {save_path}")

if __name__ == "__main__":
    from data_loader import get_universe_data
    from features import build_features
    from processing import get_splits, scale_features
    from models import get_base_models, get_meta_learner
    from stack import train_stacking_ensemble
    
    # 1. Full Pipeline
    t_df, m_df, p_dict = get_universe_data()
    full_df = build_features(t_df, m_df, p_dict)
    X_train, y_train, X_val, y_val, X_test, y_test = get_splits(full_df)
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    
    # 2. Train
    bases = get_base_models()
    meta = get_meta_learner()
    fitted_bases, trained_meta = train_stacking_ensemble(bases, meta, X_train_s, y_train, X_val_s, y_val)
    
    # 3. Evaluate
    generate_predictions(fitted_bases, trained_meta, X_test_s, y_test, scaler)