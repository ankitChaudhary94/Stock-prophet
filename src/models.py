from sklearn.linear_model import LinearRegression # Add this at the top
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

def get_base_models(random_state=42):
    """
    Returns a dictionary of diverse base models with initial hyperparameters.
    These hyperparameters should be tuned on the Validation set later.
    """
    models = {
        # 1. Linear Model (Good baseline, handles noise well)
        'elastic_net': ElasticNet(
            alpha=0.01,        # Regularization strength
            l1_ratio=0.1,      # Closer to 0 (Ridge) behaves better for correlated financial features
            random_state=random_state,
            max_iter=10000
        ),
        
        # 2. Random Forest (Parallel bagging, robust to outliers)
        'random_forest': RandomForestRegressor(
            n_estimators=100,  # Number of trees
            max_depth=5,       # Shallow depth to prevent overfitting on noisy data
            min_samples_leaf=10, # Require roughly 10 days in a leaf to make a decision
            n_jobs=-1,         # Use all CPU cores
            random_state=random_state
        ),
        
        # 3. Gradient Boosting (Sequential boosting, high performance)
        'gbrt': GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05, # Slower learning rate for stability
            max_depth=3,        # Very shallow trees (weak learners)
            subsample=0.8,      # Train on random 80% of data each step (reduces variance)
            random_state=random_state
        )
    }
    return models


def get_meta_learner(random_state=42):
    """
    Updated: Use LinearRegression with positive=True to avoid zeroing out weights.
    """
    return LinearRegression(positive=True, fit_intercept=False)

if __name__ == "__main__":
    # Quick test to ensure everything initializes correctly
    models = get_base_models()
    meta = get_meta_learner()
    print("Models Initialized Successfully:")
    for name, model in models.items():
        print(f" - {name}: {model}")
    print(f" - meta_learner: {meta}")