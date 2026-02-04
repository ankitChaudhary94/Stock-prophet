# Capstone Project: Next-Day Stock Return Prediction

## 1. Overview
**Goal:** Predict the next-day return and price direction for AAPL using an ensemble of Machine Learning models.
**Methodology:** Used a Walk-Forward validation approach (Train: 2018, Val: 2019, Test: 2020-Q1) to prevent data leakage.

## 2. Data & Features
* **Target:** AAPL (Daily Adjusted Close Returns).
* **Context:** Market (QQQ) and Sector Peers (MSFT, GOOGL, AMZN, FB, NVDA).
* **Key Features:**
    * Rolling Volatility (5, 20, 63 days).
    * Expanding Window OLS Betas (Sensitivity to Market/Sector).
    * Lagged Returns and Momentum gaps.

## 3. Models & Ensemble
* **Base Models:** ElasticNet, Random Forest, Gradient Boosting (GBRT).
* **Ensemble Strategy:** Stacking with a Linear Meta-Learner (Non-negative weights).
* **Outcome:** The ensemble favored the **GBRT** model (Weight: 0.11) and ignored ElasticNet/RF.

## 4. Results (Test Set: 2020 Q1)
| Model | MAE | RMSE | Sign Accuracy |
|-------|-----|------|---------------|
| ElasticNet | 0.0295 | 0.0422 | 41.94% |
| Random Forest | 0.0287 | 0.0417 | **59.68%** |
| GBRT | 0.0278 | 0.0412 | 56.45% |
| **Ensemble** | **0.0288** | **0.0413** | **56.45%** |

*Observation:* Random Forest actually achieved the highest directional accuracy (59.68%), likely due to its robustness against the high volatility seen in early 2020 (COVID crash start).

## 5. Limitations
* **Raw Price Features:** The model relied on 'High'/'Low' prices. Since prices are non-stationary, future work should use ratios (e.g., Price/SMA) instead.
* **Regime Change:** The Test period (2020) contained a major market crash, which differs significantly from the Training period (2018-2019).