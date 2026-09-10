# European Football Analytics & Prediction Platform

> **End-to-end football analytics platform combining data engineering, feature engineering, predictive machine learning, Power BI business intelligence dashboards, and interactive live prediction applications.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-F2C811.svg?logo=powerbi&logoColor=black)](https://powerbi.microsoft.com)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 1. Project Overview

The **European Football Analytics & Prediction Platform** is a multi-tier analytics and machine learning solution designed to analyze European football performance across major leagues (Premier League, La Liga, Bundesliga, Serie A, Ligue 1, and the UEFA Champions League). 

The platform bridges the gap between historical tabular data analysis and real-time operational forecasting by executing:
- **Data Engineering:** Ingesting, cleaning, and linking over 600,000 granular match events, 55,000 player profiles, and 24,000 fixtures.
- **Feature Engineering:** Calculating rolling 5-match form, dynamic momentum indexes, market value differentials, and rest day disparities.
- **Predictive Machine Learning:** Training multi-class match outcome classifiers, relegation risk estimators, and player market valuation regressors.
- **Business Intelligence:** Interactive 2-page Power BI dashboards with custom pitch styling and dynamic DAX aggregations.
- **Interactive Applications:** A Streamlit web dashboard and Telegram bot consuming real-time fixture feeds from the `football-data.org` REST API.

---

## 🏗️ 2. End-to-End Architecture

```mermaid
graph TD
    subgraph Data Layer
        TM[Transfermarkt Data: Clubs, Players, Valuations, Injuries]
        SS[Sofascore Data: 600K+ Match Events, xG, xA, Ratings]
        API[football-data.org: Live Scheduled Fixtures API]
    end

    subgraph Data Engineering & Preparation
        DC[01_data_cleaning.ipynb: Standardize IDs, Impute xG/xA/Height, Parse EUR]
        FE[03_feature_engineering.ipynb: Rolling 5-Game Form, Goal Deltas, Momentum]
        Sample[data/sample/: Curated 1,000-Row Representative Datasets]
    end

    subgraph Analytics & Intelligence
        EDA[02_exploratory_data_analysis.ipynb: Correlation Matrices & Distributions]
        PBI[Power BI Dashboard: Match Dynamics, Standings, Team Efficiency]
    end

    subgraph Machine Learning Pipeline
        ML[04_predictive_modeling.ipynb: Model Selection, Cross-Validation, Tuning]
        M1[Match Outcome Classifier: Bagging / RF - 58.2% 3-Class / 68% Binary]
        M2[Relegation Predictor: Random Forest / Bagging - 89.2% Accuracy]
        M3[Player Valuation Regressor: Random Forest / Bagging - R² = 0.708]
    end

    subgraph Application & Serving
        ST[Streamlit Web App: Interactive Match Prediction & Model Center]
        TG[Telegram Bot: Live Fixture Forecasts & Player Valuation Lookup]
    end

    TM & SS --> DC
    DC --> FE
    FE --> Sample
    FE --> EDA
    FE --> PBI
    FE --> ML
    ML --> M1 & M2 & M3
    M1 & M2 & M3 --> ST & TG
    API --> ST & TG
```

---

## 📊 3. Project Highlights & Verified Metrics

| Dimension | Primary Objective | Tested Algorithms | Best Model | Key Evaluation Result |
| :--- | :--- | :--- | :--- | :--- |
| **Match Outcome Forecasting** | Multi-class Result (Home / Draw / Away) | Logistic Regression, Decision Tree, KNN, Random Forest, Bagging | **Bagging Classifier** | **58.2% Multi-Class Accuracy** (~68% Binary Baseline) |
| **Relegation Risk Prediction** | Binary League Status (Relegated 0/1) | Logistic Regression, Decision Tree, KNN, Random Forest, Bagging, XGBoost | **Random Forest Classifier** | **89.25% Accuracy** (0.63 Macro F1, 0.94 Negative Class F1) |
| **Player Market Valuation** | Transfer Value in EUR (`marketValue`) | Linear Regression, Decision Tree, Random Forest, Bagging Regressor | **Random Forest Regressor** | **$R^2 = 0.708$**, **MAE = €0.69M** (Log-scale / Normalized) |
| **Data Processing Scale** | Multi-table Ingestion & Cleaning | Pandas, NumPy, Scikit-Learn | **01_data_cleaning.ipynb** | **611,223 Match Events**, **55,386 Players**, **24,685 Matches** |

---

## 📈 4. Interactive Power BI Dashboards

The repository includes a customized 2-page Power BI report (`dashboard/football_analytics.pbix`) utilizing bespoke football pitch layouts and custom DAX measures.

### Page 1: Match Overview & League Dynamics
Displays aggregate competition KPIs (Total Matches, Total Goals, Total Injuries, Draws, Home Wins, Average Goals/Match), match outcome breakdowns, goals scored per club, and dynamic league standings.

![Match Overview](assets/dashboards/match-overview.png)

### Page 2: Team Performance & Goal Efficiency
Visualizes team-level offensive and defensive capabilities (Clustered Bar Charts of Most Winning Teams, Top Scoring Attacks, Least Conceded Defenses) alongside a Goals For vs Goals Against quadrant scatter plot.

![Team Performance](assets/dashboards/team-performance.png)

---

## 🧠 5. Predictive Machine Learning

The machine learning workflow (`notebooks/04_predictive_modeling.ipynb`) evaluates multiple model families across three distinct analytical challenges:

### A. Match Result Prediction (3-Class Classification)
- **Problem Statement:** Forecast whether the hosting club will achieve a Home Win (`H`), Draw (`D`), or Away Win (`A`).
- **Feature Set:** Rolling 5-match points differential (`points_difference_last5`), goals differential (`goals_difference_last5`), club market valuation disparity (`market_value_difference`), home/away momentum, and cold-start flags.
- **Top Model:** Bagging Classifier & Random Forest (~58.2% 3-class accuracy).

| Model Comparison | Confusion Matrix | Feature Importance |
| :---: | :---: | :---: |
| ![Match Models](assets/ml-results/match-prediction-model-comparison.png) | ![Match CM](assets/ml-results/match-prediction-confusion-matrix.png) | ![Match Importance](assets/ml-results/match-prediction-feature-importance.png) |

---

### B. Relegation Risk Classification
- **Problem Statement:** Identify teams at risk of relegation based on defensive stability, points efficiency, and squad profile.
- **Top Model:** Random Forest Classifier achieving **89.25% Accuracy**.

| Model Comparison | Confusion Matrix | Feature Importance |
| :---: | :---: | :---: |
| ![Relegation Models](assets/ml-results/relegation-model-comparison.png) | ![Relegation CM](assets/ml-results/relegation-confusion-matrix.png) | ![Relegation Importance](assets/ml-results/relegation-feature-importance.png) |

---

### C. Player Market Valuation (Regression)
- **Problem Statement:** Predict fair player transfer value in EUR given player age, peak age window (24–29), height, position, preferred foot, and club financial stature.
- **Top Model:** Random Forest Regressor (**$R^2 = 0.708$**, MAE = €0.69M).

| $R^2$ Comparison | Actual vs Predicted | Feature Importance |
| :---: | :---: | :---: |
| ![Player R2](assets/ml-results/player-value-r2-comparison.png) | ![Player Scatter](assets/ml-results/player-value-actual-vs-predicted.png) | ![Player Importance](assets/ml-results/player-value-feature-importance.png) |

---

## 💻 6. Interactive Applications

The platform includes two live interfaces consuming pre-trained model artifacts and real-time football data:

### 1. Streamlit Web Application (`app/streamlit_app.py`)
- **Control Room:** Real-time system status, model artifact inspection, and top-confidence fixture spotlight.
- **Match Predictor:** Interactive form allowing users to input hypothetical team form and financial metrics to calculate win/draw/loss probability distributions.
- **Upcoming Predictions:** Automatically loads scheduled fixtures, computes form deltas, and outputs model predictions.

| Streamlit Home Dashboard | Interactive Match Predictor |
| :---: | :---: |
| ![Streamlit Overview](assets/app-demo/streamlit-overview.png) | ![Streamlit Predictor](assets/app-demo/streamlit-match-predictor.png) |

| Prediction Results & Probability Profile | Upcoming Fixtures Center |
| :---: | :---: |
| ![Streamlit Results](assets/app-demo/streamlit-prediction-results.png) | ![Streamlit Upcoming](assets/app-demo/streamlit-upcoming-fixtures.png) |

---

### 2. Telegram Bot Assistant (`app/telegram_bot.py`)
An interactive bot providing on-demand analytics directly inside Telegram:
- `/predict`: Calculates match probabilities between two clubs using `mr_bag.pkl`.
- `/player`: Estimates player transfer value given age, position, foot, and club league tier.
- `/standings`: Displays league tables across major European competitions.
- `/upcoming`: Retrieves scheduled fixtures from `football-data.org` REST API.

---

## 🧹 7. Data Pipeline & Feature Engineering

1. **Data Cleaning (`notebooks/01_data_cleaning.ipynb`):**
   - Standardized entity identifiers across clubs, players, and matches.
   - Handled missing numeric metrics via position-grouped medians (e.g., player height, $xG$, $xA$, Sofascore match ratings).
   - Converted currency strings (`€45.00m`, `€500k`) into numeric float EUR representations.
   - Split compound score strings (`2:1`) into structured home/away integer columns.
2. **Feature Engineering (`notebooks/03_feature_engineering.ipynb`):**
   - **Rolling Window Aggregations:** 5-match rolling points, goals scored, goals conceded, and clean sheet rates.
   - **Differential Indicators:** `market_value_diff`, `form_diff`, `goals_for_diff`, `injury_diff`, and `rest_days_diff`.
   - **Momentum Index:** Exponentially weighted recent form tracking trajectory and team momentum.

---

## 📁 8. Repository Structure

```
football-analytics-platform/
│
├── README.md                                  # Main project documentation
├── requirements.txt                           # Minimal pinned dependencies
├── .gitignore                                 # Git ignore rules
├── .env.example                               # Environment template for API keys
│
├── notebooks/                                 # Sequential Jupyter analytical pipeline
│   ├── 01_data_cleaning.ipynb                 # 10-stage master data cleaning pipeline
│   ├── 02_exploratory_data_analysis.ipynb     # EDA, correlations & goal distributions
│   ├── 03_feature_engineering.ipynb           # Rolling form, momentum & market value deltas
│   └── 04_predictive_modeling.ipynb           # ML training, cross-validation & tuning
│
├── data/                                      # Data artifacts and sample schemas
│   ├── README.md                              # Data dictionary and entity relations
│   ├── upcoming_matches.csv                   # Live scheduled fixtures for inferencing
│   └── sample/                                # 1,000-row representative sample datasets
│       ├── clubs_sample.csv
│       ├── club_profiles_sample.csv
│       ├── players_sample.csv
│       ├── matches_sample.csv
│       ├── injuries_sample.csv
│       ├── standings_sample.csv
│       ├── player_stats_sample.csv
│       ├── team_stats_sample.csv
│       ├── match_lineups_sample.csv
│       └── match_metadata_sample.csv
│
├── dashboard/                                 # Business intelligence assets
│   └── football_analytics.pbix                # 2-page interactive Power BI dashboard
│
├── app/                                       # Production applications
│   ├── streamlit_app.py                       # Streamlit web dashboard & predictor
│   ├── telegram_bot.py                        # Telegram bot assistant
│   └── config.toml                            # Streamlit theme configuration
│
├── models/                                    # Serialized models & feature scalers
│   ├── README.md                              # Model loading & inference guide
│   ├── mr_bag.pkl                             # Match Outcome Bagging Classifier (~18.8 MB)
│   ├── rel_rf.pkl                             # Relegation Random Forest Classifier (~1.6 MB)
│   ├── pmv_dt.pkl                             # Player Market Value Decision Tree (~4.4 MB)
│   ├── mr_scaler.pkl                          # Match feature StandardScaler
│   ├── mr_features.pkl                        # Match feature column list
│   ├── rel_scaler.pkl                         # Relegation feature StandardScaler
│   ├── rel_features.pkl                       # Relegation feature column list
│   ├── pmv_scaler.pkl                         # Player valuation StandardScaler
│   ├── pmv_foot_enc.pkl                       # Preferred foot LabelEncoder
│   ├── pmv_position_enc.pkl                   # Player position LabelEncoder
│   └── pmv_features.pkl                       # Player valuation feature list
│
├── docs/                                      # Technical specifications & reports
│   ├── project_documentation.docx             # Detailed team project report
│   ├── academic_project_brief.pdf             # Academic project requirements specification
│   └── data_dictionary.md                     # Comprehensive technical column dictionary
│
└── assets/                                    # Visual media and charts
    ├── dashboards/                            # Power BI report exports
    ├── ml-results/                            # Real model evaluation curves & confusion matrices
    └── app-demo/                              # Streamlit UI screenshots
```

---

## 🚀 9. How to Run Locally

### 1. Clone Repository & Create Environment
```bash
git clone https://github.com/MohameddTamerr/football-analytics-platform.git
cd football-analytics-platform

# Create virtual environment
python -m venv .venv

# Activate environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
# Copy template configuration
cp .env.example .env

# Edit .env to add your API keys (optional for local Streamlit mode):
# TELEGRAM_BOT_TOKEN=your_token_here
# FOOTBALL_DATA_TOKEN=your_token_here
```

### 3. Launch Streamlit Web Application
```bash
streamlit run app/streamlit_app.py
```
*Access the interface locally at `http://localhost:8501`.*

### 4. Launch Telegram Bot Assistant (Optional)
```bash
python app/telegram_bot.py
```

### 5. Run Jupyter Analysis Notebooks
```bash
jupyter notebook notebooks/
```

---

## ⚠️ 10. Limitations & Analytical Assumptions

1. **Stochastic Nature of Football:** Football outcomes are inherently probabilistic; a 58.2% 3-class prediction accuracy reflects high statistical quality given low-scoring variances and red-card/injury externalities.
2. **Sample Data in Git:** Due to GitHub file size limitations, raw 160+ MB CSV files are excluded; sample files in `data/sample/` provide schema validation and instant local test execution.
3. **API Dependency:** Live fixture features depend on third-party uptime and rate limits from `football-data.org`.

---

## 📜 11. Data Sources & Attribution

- **Transfermarkt:** Historical squad metadata, transfer values, player demographics, and injury timelines.
- **Sofascore:** In-match player event data, expected goals ($xG$), expected assists ($xA$), and tactical ratings.
- **football-data.org:** Live match fixture scheduling and European league table feeds.

> **Disclaimer:** This project is developed strictly for academic, research, and portfolio demonstration purposes. It is not affiliated with, maintained by, or endorsed by Transfermarkt, Sofascore, or football-data.org.
