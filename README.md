# Housing Price Estimation — AIT511 ML Project-II

## Problem Statement
Predict median house values in California districts using census data (Problem 4.2 — Regression).

## Dataset
- **California Housing Dataset** (StatLib / scikit-learn)
- 20,640 census block groups, 8 input features, 1 target (MedHouseVal)
- Target: Median house value in units of $100,000

## Project Structure

```
ML_Project2_HousePriceEstimation/
├── 01_EDA_and_Analysis.py              # Exploratory Data Analysis
├── 02_Preprocessing_and_Feature_Engineering.py  # Data preprocessing
├── 03_Model_Training_and_Comparison.py # Train 10 regression models
├── 04_Unsupervised_Learning.py         # PCA/SVD + K-Means/GMM
├── 05_streamlit_app.py                 # Interactive web application
├── california_housing.csv              # Dataset
├── requirements.txt                    # Python dependencies
├── README.md                           # This file
├── plots/                              # All generated visualizations (21 plots)
├── models/                             # Saved models and pipelines
│   ├── best_model.pkl                  # Best model (Gradient Boosting)
│   ├── scaler.pkl                      # StandardScaler
│   ├── feature_cols.pkl                # Feature names
│   └── *.pkl                           # All trained models
├── reports/                            # Step-by-step reports
│   ├── 01_EDA_Report.txt
│   ├── 02_Preprocessing_Report.txt
│   ├── 03_Model_Training_Report.txt
│   ├── 04_Unsupervised_Report.txt
│   └── model_comparison.csv
├── X_train.csv / X_test.csv            # Train/test features
├── y_train.csv / y_test.csv            # Train/test targets
└── X_train_scaled.csv / X_test_scaled.csv  # Scaled features
```

## Setup & Installation

```bash
pip install -r requirements.txt
```

## Running the Pipeline

Execute scripts in order:
```bash
python 01_EDA_and_Analysis.py
python 02_Preprocessing_and_Feature_Engineering.py
python 03_Model_Training_and_Comparison.py
python 04_Unsupervised_Learning.py
```

## Running the Streamlit App

```bash
streamlit run 05_streamlit_app.py
```

## Models Implemented

### Supervised (Regression)
| # | Model | Test R² | Test MAE |
|---|-------|---------|----------|
| 1 | OLS (statsmodels) | 0.6572 | 0.4869 |
| 2 | Linear Regression | 0.6572 | 0.4869 |
| 3 | Polynomial Regression (deg=2) | 0.7201 | 0.4240 |
| 4 | Ridge Regression (L2) | 0.6572 | 0.4869 |
| 5 | Lasso Regression (L1) | 0.6571 | 0.4869 |
| 6 | Bayesian Ridge | 0.6572 | 0.4869 |
| 7 | Decision Tree | 0.6967 | 0.4235 |
| 8 | Bagging Regressor | 0.7753 | 0.3684 |
| 9 | Random Forest | 0.8035 | 0.3324 |
| **10** | **Gradient Boosting** | **0.8401** | **0.3026** |

**Best Model: Gradient Boosting** (R²=0.84, MAE=$30,258)

### Unsupervised
- **PCA**: 6 components capture 91.8% variance
- **SVD**: Equivalent results to PCA on centered data
- **K-Means**: Optimal K=5 (Silhouette=0.2117)
- **GMM**: Optimal K=10 (by BIC)

## Key Findings
1. **MedInc** (median income) is the strongest predictor (r=0.69)
2. Location (Latitude/Longitude) encodes crucial spatial effects
3. Gradient Boosting achieves best balance of accuracy and generalization
4. 5 natural housing clusters align with income/location segments
5. Feature engineering (BedroomRatio, IncomePerRoom) improves tree models

## Evaluation Metrics
- **MAE** — Mean Absolute Error (primary)
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of Determination
- 5-fold cross-validation for top models

## Tools & Libraries
Python 3.13, pandas, numpy, matplotlib, seaborn, scikit-learn, statsmodels, streamlit, joblib
