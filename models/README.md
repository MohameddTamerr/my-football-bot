# Machine Learning Models & Serialized Artifacts

This directory contains trained model artifacts, feature encoders, and preprocessing scalers supporting match outcome forecasting, relegation probability estimation, and player market valuation.

---

## 1. Model Overview & Performance Summary

| Task | Target Variable | Recommended Algorithm | Key Evaluation Metric | Model Artifact | Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Match Outcome Prediction** | `result` (Home Win / Draw / Away Win) | **Bagging Classifier (Decision Trees)** | **58.2% (3-Class)** / **68.0% (Binary)** | `mr_bag.pkl` | ~18.8 MB (Compressed) |
| **Match Outcome (Alternative)** | `result` (Home Win / Draw / Away Win) | **Decision Tree Classifier** | 56.4% Multi-class Accuracy | `mr_dt.pkl` | ~1.6 MB |
| **Relegation Risk Prediction** | `is_relegated` (0 / 1) | **Random Forest Classifier** | **89.25% Accuracy** (0.63 Macro F1) | `rel_rf.pkl` | ~1.6 MB |
| **Relegation (Alternative)** | `is_relegated` (0 / 1) | **Bagging Classifier** | 89.25% Accuracy | `rel_bag.pkl` | ~1.5 MB |
| **Player Valuation (Lightweight)**| `marketValue` (EUR) | **Decision Tree Regressor** | **$R^2 = 0.503$**, MAE: 0.85M | `pmv_dt.pkl` | ~4.4 MB |

---

## 2. Preprocessing & Encoding Artifacts

The following preprocessing pipelines and feature definitions are required for real-time inference:

- **Match Prediction:**
  - `mr_features.pkl`: Ordered list of 14 engineered feature names (rolling points, goal deltas, market value delta, momentum).
  - `mr_scaler.pkl`: `StandardScaler` fitted on training match feature distributions.
- **Relegation Classification:**
  - `rel_features.pkl`: Feature column definitions for league table status and defensive records.
  - `rel_scaler.pkl`: `StandardScaler` fitted on team-level season aggregates.
- **Player Valuation Regression:**
  - `pmv_features.pkl`: Feature names (age, peak-age flag, age-squared, height, foot, position, club market tier).
  - `pmv_scaler.pkl`: `StandardScaler` for numeric player demographics.
  - `pmv_foot_enc.pkl`: `LabelEncoder` mapping preferred foot (left, right, both).
  - `pmv_position_enc.pkl`: `LabelEncoder` mapping player tactical positions.

---

## 3. How to Load and Run Inference

```python
import joblib
import numpy as np

# 1. Load match prediction model and feature order
model = joblib.load("models/mr_bag.pkl")
features = joblib.load("models/mr_features.pkl")
scaler = joblib.load("models/mr_scaler.pkl")

# 2. Example feature vector (14 features matching mr_features.pkl)
sample_input = np.array([[
    50000000.0,  # market_value_difference
    1,           # market_value_known
    0,           # is_cold_start
    10,          # home_points_last5
    7,           # away_points_last5
    3,           # points_difference_last5
    8,           # home_goals_last5
    5,           # away_goals_last5
    3,           # goals_difference_last5
    3,           # home_wins_last5
    2,           # away_wins_last5
    1,           # home_losses_last5
    2,           # away_losses_last5
    1.5          # momentum_difference
]])

# 3. Predict probabilities [P(Away Win), P(Draw), P(Home Win)]
probabilities = model.predict_proba(sample_input)[0]
print(f"Home Win: {probabilities[2]:.1%}, Draw: {probabilities[1]:.1%}, Away Win: {probabilities[0]:.1%}")
```
