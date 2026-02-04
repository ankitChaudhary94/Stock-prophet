import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from models import get_base_models
from processing import get_splits, scale_features
from data_loader import get_universe_data
from features import build_features

def plot_feature_importance():
    # Load Data
    t_df, m_df, p_dict = get_universe_data()
    df = build_features(t_df, m_df, p_dict)
    X_train, y_train, _, _, _, _ = get_splits(df)
    X_train_s, _, _, _ = scale_features(X_train, X_train, X_train)
    
    # Train GBRT (Since it was the winner in your stack)
    model = get_base_models()['gbrt']
    model.fit(X_train_s, y_train)
    
    # Extract Importances
    importance = pd.DataFrame({
        'Feature': X_train_s.columns,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False).head(10)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
    plt.title('Top 10 Features Driving the Prediction (GBRT)')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("✅ Saved plot to feature_importance.png")

if __name__ == "__main__":
    plot_feature_importance()