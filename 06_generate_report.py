"""
==============================================================================
 STEP 06 — GENERATE FINAL CONSOLIDATED REPORT
 Housing Price Estimation | AIT511 ML Project-II
==============================================================================
 Generates a comprehensive text report consolidating all analysis steps.
==============================================================================
"""

import os

REPORT_DIR = 'reports'
os.makedirs(REPORT_DIR, exist_ok=True)

# Read all step reports
def read_report(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    return "[Report not found]"

report = f"""
################################################################################
#                                                                              #
#          HOUSING PRICE ESTIMATION — FINAL PROJECT REPORT                     #
#          AIT511 Machine Learning — Course Project-II                         #
#                                                                              #
#          Problem 4.2: Housing Price Estimation (Regression)                  #
#          Dataset: California Housing (StatLib / scikit-learn)                 #
#                                                                              #
################################################################################

Generated: December 9, 2026

================================================================================
TABLE OF CONTENTS
================================================================================

  1. Introduction ......................................................... Pg 1
  2. Dataset Description .................................................. Pg 1
  3. Exploratory Data Analysis (EDA) ...................................... Pg 2
  4. Data Preprocessing & Feature Engineering ............................. Pg 4
  5. Model Training & Comparison .......................................... Pg 5
  6. Unsupervised Learning ................................................ Pg 7
  7. Streamlit Application ................................................ Pg 8
  8. Conclusions & Future Work ............................................ Pg 9


================================================================================
1. INTRODUCTION
================================================================================

This project addresses the housing price estimation problem using the California
Housing dataset. The goal is to predict the median house value for California
districts (census block groups) based on 8 demographic and geographic features.

We implement a complete machine learning pipeline:
  - Exploratory Data Analysis (EDA)
  - Data Preprocessing & Feature Engineering
  - 10 Supervised Regression Models
  - Unsupervised Learning (PCA/SVD for dimensionality reduction, K-Means/GMM)
  - Interactive Streamlit Web Application for real-time predictions

Evaluation metrics: MAE (Mean Absolute Error), RMSE (Root Mean Squared Error),
and R-squared (Coefficient of Determination).


================================================================================
2. DATASET DESCRIPTION
================================================================================

  Source         : StatLib repository (1990 California Census)
  Loaded via     : sklearn.datasets.fetch_california_housing
  Total Records  : 20,640 census block groups
  Features       : 8 continuous input features
  Target         : MedHouseVal (Median House Value, $100K units)
  Missing Values : 0
  Duplicate Rows : 0

  Feature Summary:
  -------------------------------------------------------------------------
  Feature        Description                              Mean     Std
  -------------------------------------------------------------------------
  MedInc         Median income ($10K units)                3.87    1.90
  HouseAge       Median house age (years)                 28.64   12.59
  AveRooms       Average rooms per household               5.43    2.47
  AveBedrms      Average bedrooms per household            1.10    0.47
  Population     Block group population                 1425.48 1132.46
  AveOccup       Average household occupancy               3.07   10.39
  Latitude       Geographic latitude                      35.63    2.14
  Longitude      Geographic longitude                   -119.57    2.00
  MedHouseVal    TARGET: Median value ($100K)              2.07    1.15
  -------------------------------------------------------------------------

  Important notes:
  - Target is CAPPED at 5.00001 ($500,001) for 965 records (4.7%)
  - All features are numeric/continuous — no categorical encoding needed
  - Geographic features (Lat/Long) encode location-based price variation


================================================================================
3. EXPLORATORY DATA ANALYSIS (EDA)
================================================================================

Script: 01_EDA_and_Analysis.py
Report: reports/01_EDA_Report.txt
Plots:  plots/01-08 (8 visualizations)

3.1 Target Variable Analysis
-----------------------------
  - Right-skewed distribution (skewness = 0.978)
  - Capped at $500K — creates a ceiling effect
  - Median ($179,700) < Mean ($206,856) confirms right skew

3.2 Feature Correlations with Target
--------------------------------------
  Feature        Pearson r    Interpretation
  ------------------------------------------------
  MedInc          0.6881      STRONGEST predictor
  AveRooms        0.1519      Weak positive
  HouseAge        0.1056      Weak positive
  Latitude       -0.1442      Weak negative (north = cheaper)
  AveOccup       -0.0237      Negligible
  Population     -0.0246      Negligible
  Longitude      -0.0460      Negligible
  AveBedrms      -0.0467      Negligible

3.3 Outlier Analysis (IQR Method)
----------------------------------
  - AveOccup: Extreme skew (97.6), max=1243 people/household
  - AveBedrms: 1,424 outliers (6.9%)
  - Population: 1,196 outliers (5.8%)
  - These represent unusual block groups (dorms, group quarters)

3.4 Multicollinearity (VIF)
-----------------------------
  - AveRooms <-> AveBedrms: Corr=0.85, VIF>6 (high)
  - Latitude <-> Longitude: VIF>8 (expected for geography)
  - Recommendation: Use ratio features, regularization, or tree models

3.5 Key EDA Insights
----------------------
  1. Income is the dominant predictor (r=0.69, explains ~47% variance)
  2. Coastal California 2-3x more expensive than inland
  3. 4 features have extreme right-skew -> need log-transform
  4. Multicollinearity between room-related features
  5. No missing data — clean dataset


================================================================================
4. DATA PREPROCESSING & FEATURE ENGINEERING
================================================================================

Script: 02_Preprocessing_and_Feature_Engineering.py
Report: reports/02_Preprocessing_Report.txt
Plots:  plots/09-11 (3 visualizations)

4.1 Outlier Clipping
---------------------
  Applied value clipping (not row removal):
  - AveRooms: clipped to [0, 20] — 69 values
  - AveBedrms: clipped to [0, 5] — 45 values
  - AveOccup: clipped to [0, 10] — 37 values
  - Population: clipped to [0, 10000] — 23 values

4.2 Feature Engineering (4 new features)
-----------------------------------------
  - BedroomRatio = AveBedrms / AveRooms  (mean=0.213)
  - RoomsPerPerson = AveRooms / AveOccup  (mean=1.957)
  - PopPerHousehold = Population / AveOccup  (mean=498.7)
  - IncomePerRoom = MedInc / AveRooms  (mean=0.716)

4.3 Log-Transformation (4 skewed features)
-------------------------------------------
  Feature         Skew Before   Skew After
  -------------------------------------------
  AveRooms            3.48          0.60
  AveBedrms           9.43          6.51
  Population          2.88         -1.06
  AveOccup            2.23          0.63

4.4 Final Feature Set (12 features)
-------------------------------------
  Original: MedInc, HouseAge, Latitude, Longitude
  Engineered: BedroomRatio, RoomsPerPerson, PopPerHousehold, IncomePerRoom
  Log-transformed: Log_AveRooms, Log_AveBedrms, Log_Population, Log_AveOccup

4.5 Train/Test Split
---------------------
  - Train: 16,512 records (80%)
  - Test:  4,128 records (20%)
  - Random state: 42
  - StandardScaler fitted on train, applied to both


================================================================================
5. MODEL TRAINING & COMPARISON
================================================================================

Script: 03_Model_Training_and_Comparison.py
Report: reports/03_Model_Training_Report.txt
Plots:  plots/12-16 (5 visualizations)

5.1 Models Implemented
-----------------------

  #   Model                       Type            Key Hyperparameters
  -----------------------------------------------------------------------
  1   OLS (statsmodels)           Linear          Full statistical summary
  2   Linear Regression           Linear          Baseline model
  3   Polynomial Regression       Non-linear      degree=2 (90 features)
  4   Ridge Regression            Regularized     alpha=1.0 (L2)
  5   Lasso Regression            Regularized     alpha=0.001 (L1)
  6   Bayesian Ridge              Probabilistic   Auto alpha/lambda
  7   Decision Tree               Tree            max_depth=10
  8   Bagging Regressor           Ensemble-Bag    50 estimators
  9   Random Forest               Ensemble-Bag    200 trees, depth=15
  10  Gradient Boosting           Ensemble-Boost  300 trees, lr=0.1

5.2 Performance Comparison (sorted by Test R2)
-----------------------------------------------

  Model                        MAE_Test  RMSE_Test   R2_Test  R2_Train
  -----------------------------------------------------------------------
  10. Gradient Boosting          0.3026    0.4578    0.8401    0.9209  *BEST*
   9. Random Forest              0.3324    0.5075    0.8035    0.9336
   8. Bagging Regressor          0.3684    0.5427    0.7753    0.8714
   3. Polynomial Reg (deg=2)     0.4240    0.6056    0.7201    0.7425
   7. Decision Tree              0.4235    0.6304    0.6967    0.8162
   1. OLS (statsmodels)          0.4869    0.6702    0.6572    0.6730
   2. Linear Regression          0.4869    0.6702    0.6572    0.6730
   4. Ridge Regression           0.4869    0.6702    0.6572    0.6730
   6. Bayesian Ridge             0.4869    0.6702    0.6572    0.6730
   5. Lasso Regression           0.4869    0.6704    0.6571    0.6728

  BEST MODEL: Gradient Boosting
  - Test R2: 0.8401 (explains 84% of variance)
  - Test MAE: 0.3026 (~$30,258 average error)
  - 5-Fold CV R2: 0.8345 (+/- 0.0038) — stable across folds

5.3 Key Observations
---------------------
  - Ensemble methods (GB, RF, Bagging) significantly outperform linear models
  - Gradient Boosting: best test R2 with reasonable overfitting gap (0.08)
  - Random Forest: highest train R2 but larger overfitting gap (0.13)
  - Linear models all perform similarly (~R2=0.66)
  - Polynomial regression captures non-linearities (R2=0.72)
  - Decision Tree overfits most (R2 gap = 0.12)

5.4 Feature Importance (Gradient Boosting)
-------------------------------------------
  Feature              Importance
  --------------------------------
  IncomePerRoom         0.3434
  MedInc                0.1971
  RoomsPerPerson        0.1292
  Longitude             0.1012
  Latitude              0.0880


================================================================================
6. UNSUPERVISED LEARNING
================================================================================

Script: 04_Unsupervised_Learning.py
Report: reports/04_Unsupervised_Report.txt
Plots:  plots/17-21 (5 visualizations)

6.1 Principal Component Analysis (PCA)
----------------------------------------
  Total components: 12 (equal to feature count)
  Components for 90% variance: 6
  Components for 95% variance: 7

  Variance explained by top components:
  PC1: 26.0%  |  PC2: 19.5%  |  PC3: 15.1%  |  PC4: 14.6%
  PC5: 10.4%  |  PC6: 6.2%   |  Cumulative (6): 91.8%

  PC1 loadings: Dominated by Log_AveRooms (0.51), RoomsPerPerson (0.47)
  PC2 loadings: Dominated by IncomePerRoom (0.42), MedInc (0.38)

6.2 Truncated SVD
-------------------
  - Equivalent results to PCA (data is centered by StandardScaler)
  - 11 components capture 99.9% variance
  - Confirms PCA findings

6.3 K-Means Clustering
------------------------
  Best K = 5 (by Silhouette Score = 0.2117)

  Cluster Profiles:
  Cluster 0: 5,213 records — Low income, urban LA area ($162K)
  Cluster 1: 5,201 records — Moderate, Northern CA ($175K)
  Cluster 2:   224 records — Rural outliers ($154K)
  Cluster 3: 3,925 records — High income, coastal ($311K)
  Cluster 4: 1,949 records — Young housing, Central CA ($210K)

6.4 Gaussian Mixture Model (GMM)
----------------------------------
  Best K = 10 (by BIC)
  - GMM identifies finer-grained subgroups
  - Lowest-price cluster: $114K (inland, low income)
  - Highest-price cluster: $287K (coastal, high income)

6.5 Key Insights
-----------------
  - Clusters strongly align with income + location segments
  - Housing market is geographically stratified
  - Confirms supervised models' feature importance findings


================================================================================
7. STREAMLIT APPLICATION
================================================================================

Script: 05_streamlit_app.py
Run:    streamlit run 05_streamlit_app.py

Features:
  1. Price Predictor — Interactive sliders for all 8 inputs, real-time prediction
  2. Model Comparison — Side-by-side performance charts for all 10 models
  3. Data Explorer — Geographic map, feature statistics, raw data view
  4. EDA Plots — Gallery of all 21 generated visualizations

The app loads the saved Gradient Boosting model (best_model.pkl) by default,
with option to select any of the 9 sklearn models for comparison.


================================================================================
8. CONCLUSIONS & FUTURE WORK
================================================================================

8.1 Summary
-----------
  - Successfully implemented end-to-end ML pipeline for housing price estimation
  - 10 supervised models + PCA/SVD + K-Means/GMM
  - Best model: Gradient Boosting (R2=0.84, MAE=$30,258)
  - Interactive Streamlit app for real-time predictions

8.2 Key Findings
-----------------
  1. Median income is the most powerful predictor of house prices
  2. Location (coastal vs inland) is the second most important factor
  3. Engineered features (IncomePerRoom, RoomsPerPerson) significantly
     improve tree-based models
  4. Ensemble methods (Gradient Boosting, Random Forest) vastly outperform
     linear approaches
  5. The dataset's target ceiling at $500K limits model performance for
     high-value properties

8.3 Limitations
----------------
  - Target capped at $500K — censored observations affect evaluation
  - 1990 census data — may not reflect current market dynamics
  - Block group aggregation loses individual property detail
  - No categorical features (property type, school ratings, etc.)

8.4 Future Work
----------------
  - Implement XGBoost, LightGBM, CatBoost for potentially better performance
  - Hyperparameter tuning with GridSearchCV / Optuna
  - Stacking ensemble (combine linear + tree models)
  - Add external features: school ratings, crime data, proximity to coast
  - Deploy Streamlit app to Streamlit Cloud or Heroku
  - Try neural network approaches (MLP, TabNet)


================================================================================
                            END OF REPORT
================================================================================

Deliverables:
  [x] 01_EDA_and_Analysis.py + report
  [x] 02_Preprocessing_and_Feature_Engineering.py + report
  [x] 03_Model_Training_and_Comparison.py + report
  [x] 04_Unsupervised_Learning.py + report
  [x] 05_streamlit_app.py (interactive application)
  [x] 21 visualization plots
  [x] 10 trained model files (.pkl)
  [x] requirements.txt
  [x] README.md
  [x] This consolidated report

================================================================================
"""

report_path = os.path.join(REPORT_DIR, 'FINAL_PROJECT_REPORT.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"Final report generated: {report_path}")
print(f"Report length: {len(report)} characters, {report.count(chr(10))} lines")
