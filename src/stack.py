import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone

def get_oof_predictions(model_name, model, X_train, y_train, X_val, y_val, n_splits=5):
    """
    Generates Out-of-Fold (OOF) predictions for the Validation set
    using an expanding window approach to prevent leakage.
    """
    print(f"Generating OOF predictions for {model_name}...")
    
    # We will fill this array with predictions for the validation set
    oof_preds = np.zeros(len(X_val))
    
    # Split validation set into chunks (e.g., 5 chunks of ~2 months each)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Iterate through the chunks of validation data
    for fold, (train_idx_val, test_idx_val) in enumerate(tscv.split(X_val)):
        # 1. Define the Expanded Training Set
        # It includes ALL of the original 2018 Train set
        # PLUS the earlier chunks of the 2019 Validation set
        X_fold_train = pd.concat([X_train, X_val.iloc[train_idx_val]])
        y_fold_train = pd.concat([y_train, y_val.iloc[train_idx_val]])
        
        # 2. Define the small chunk we want to predict (current slice of Val)
        X_fold_test = X_val.iloc[test_idx_val]
        
        # 3. Clone and Train the Model
        # We clone to ensure we start with a fresh model each time
        temp_model = clone(model)
        temp_model.fit(X_fold_train, y_fold_train)
        
        # 4. Predict
        preds = temp_model.predict(X_fold_test)
        
        # 5. Store Predictions in the correct positions
        oof_preds[test_idx_val] = preds
        
    # NOTE: TimeSeriesSplit skips the very first chunk of validation data 
    # because it needs *some* validation data to be 'train' and *some* to be 'test'.
    # To fix this, we fit on strictly X_train (2018) and predict that first chunk.
    # The 'test_idx' of the first split starts after the first chunk.
    
    first_test_idx = tscv.split(X_val).__next__()[1] # Indices of the FIRST test block
    first_chunk_end = first_test_idx[0]              # Where that block starts
    
    # Predict the missing first chunk using only 2018 data
    if first_chunk_end > 0:
        initial_model = clone(model)
        initial_model.fit(X_train, y_train)
        initial_preds = initial_model.predict(X_val.iloc[:first_chunk_end])
        oof_preds[:first_chunk_end] = initial_preds
        
    return oof_preds

def train_stacking_ensemble(base_models, meta_learner, X_train, y_train, X_val, y_val):
    """
    1. Generates OOF predictions for all base models on Val.
    2. Trains the Meta-Learner on those predictions.
    3. Refits Base Models on all available data (Train + Val).
    """
    # --- Stage 1: Generate Meta-Features (Z) ---
    meta_features = pd.DataFrame(index=X_val.index)
    
    for name, model in base_models.items():
        # Get safe predictions for 2019
        preds = get_oof_predictions(name, model, X_train, y_train, X_val, y_val)
        meta_features[name] = preds
        
    print("\nTraining Meta-Learner on OOF predictions...")
    # The meta-learner learns: "When RF says X and GBRT says Y, who is right?"
    meta_learner.fit(meta_features, y_val)
    
    print("Meta-Learner Coefficients (Weights):")
    for name, coef in zip(base_models.keys(), meta_learner.coef_):
        print(f" - {name}: {coef:.4f}")
        
    # --- Stage 2: Refit Base Models for Final Testing ---
    print("\nRefitting Base Models on Train + Validation (2018-2019)...")
    
    # Combine 2018 and 2019
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    
    fitted_base_models = {}
    for name, model in base_models.items():
        print(f"Refitting {name}...")
        final_model = clone(model)
        final_model.fit(X_full, y_full)
        fitted_base_models[name] = final_model
        
    return fitted_base_models, meta_learner

if __name__ == "__main__":
    # Test the stacking pipeline
    from data_loader import get_universe_data
    from features import build_features
    from processing import get_splits, scale_features
    from models import get_base_models, get_meta_learner
    
    # 1. Load & Process
    t_df, m_df, p_dict = get_universe_data()
    full_df = build_features(t_df, m_df, p_dict)
    X_train, y_train, X_val, y_val, X_test, y_test = get_splits(full_df)
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    
    # 2. Initialize Models
    bases = get_base_models()
    meta = get_meta_learner()
    
    # 3. Run Stacking
    fitted_bases, trained_meta = train_stacking_ensemble(bases, meta, X_train_s, y_train, X_val_s, y_val)