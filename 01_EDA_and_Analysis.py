"""
=============================================================================
ML Project-II: Housing Price Estimation
AIT511 — Machine Learning
=============================================================================
Dataset: California Housing (scikit-learn built-in)
   - Source: StatLib, 1997 Pace & Barry
   - 20,640 census block groups
   - 8 input features + 1 target (MedHouseVal)
   - Target: Median house value in $100,000s for California districts
   
Problem: Build a regression model to estimate housing prices using geographic,
demographic, and property-related attributes.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import os

OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(OUT, 'plots'), exist_ok=True)

# ============================================================
# 1. LOAD DATASET
# ============================================================
print("=" * 70)
print("1. DATASET LOADING AND OVERVIEW")
print("=" * 70)

housing = fetch_california_housing(as_frame=True)
df = housing.frame  # includes features + target
print(f"\nDataset: California Housing")
print(f"Source: scikit-learn (StatLib repository)")
print(f"Records: {df.shape[0]:,}")
print(f"Features: {df.shape[1] - 1} input + 1 target")
print(f"Target Variable: MedHouseVal (Median House Value in $100,000s)")

print("\n--- Feature Descriptions ---")
feature_desc = {
    'MedInc': 'Median income in block group (tens of thousands USD)',
    'HouseAge': 'Median house age in block group (years)',
    'AveRooms': 'Average number of rooms per household',
    'AveBedrms': 'Average number of bedrooms per household',
    'Population': 'Block group population',
    'AveOccup': 'Average number of household members',
    'Latitude': 'Block group latitude',
    'Longitude': 'Block group longitude',
    'MedHouseVal': 'TARGET: Median house value ($100,000s)'
}
for feat, desc in feature_desc.items():
    print(f"  {feat:15s} — {desc}")

# Save dataset to CSV
df.to_csv(os.path.join(OUT, 'california_housing.csv'), index=False)
print(f"\nDataset saved to california_housing.csv")

# ============================================================
# 2. BASIC STATISTICS
# ============================================================
print("\n" + "=" * 70)
print("2. BASIC STATISTICS")
print("=" * 70)

print("\n--- Data Types ---")
print(df.dtypes.to_string())

print("\n--- Shape ---")
print(f"Rows: {df.shape[0]:,}, Columns: {df.shape[1]}")

print("\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing.to_string())
print(f"\nTotal missing values: {missing.sum()}")

print("\n--- Duplicate Rows ---")
dupes = df.duplicated().sum()
print(f"Duplicate rows: {dupes}")

print("\n--- Descriptive Statistics ---")
desc_stats = df.describe().T
desc_stats['IQR'] = desc_stats['75%'] - desc_stats['25%']
desc_stats['skewness'] = df.skew()
desc_stats['kurtosis'] = df.kurtosis()
print(desc_stats.round(3).to_string())

# ============================================================
# 3. TARGET VARIABLE ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("3. TARGET VARIABLE ANALYSIS (MedHouseVal)")
print("=" * 70)

target = df['MedHouseVal']
print(f"\nMean:   ${target.mean() * 100000:>12,.0f}")
print(f"Median: ${target.median() * 100000:>12,.0f}")
print(f"Std:    ${target.std() * 100000:>12,.0f}")
print(f"Min:    ${target.min() * 100000:>12,.0f}")
print(f"Max:    ${target.max() * 100000:>12,.0f}")
print(f"Skewness: {target.skew():.3f}")
print(f"Kurtosis: {target.kurtosis():.3f}")

# Check for capped values
capped_count = (target == target.max()).sum()
print(f"\nCapped values at max ({target.max()}): {capped_count} ({capped_count/len(target)*100:.1f}%)")
print("  → Target is capped at $500,001 — these are censored observations")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(target, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].axvline(target.mean(), color='red', linestyle='--', label=f'Mean: {target.mean():.2f}')
axes[0].axvline(target.median(), color='orange', linestyle='--', label=f'Median: {target.median():.2f}')
axes[0].set_xlabel('MedHouseVal ($100K)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Median House Values')
axes[0].legend(fontsize=8)

axes[1].hist(np.log1p(target), bins=50, color='seagreen', edgecolor='white', alpha=0.8)
axes[1].set_xlabel('log(1 + MedHouseVal)')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Log-Transformed Target Distribution')

stats.probplot(target, dist="norm", plot=axes[2])
axes[2].set_title('Q-Q Plot of MedHouseVal')

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '01_target_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/01_target_distribution.png")

# ============================================================
# 4. FEATURE DISTRIBUTIONS
# ============================================================
print("\n" + "=" * 70)
print("4. FEATURE DISTRIBUTIONS")
print("=" * 70)

features = [c for c in df.columns if c != 'MedHouseVal']

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for i, feat in enumerate(features):
    ax = axes[i // 4, i % 4]
    ax.hist(df[feat], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    ax.set_title(f'{feat}\nSkew={df[feat].skew():.2f}, Kurt={df[feat].kurtosis():.2f}', fontsize=9)
    ax.set_xlabel(feat)

plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '02_feature_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/02_feature_distributions.png")

print("\n--- Skewness Analysis ---")
for feat in features:
    sk = df[feat].skew()
    label = "highly skewed" if abs(sk) > 2 else "moderately skewed" if abs(sk) > 1 else "approx symmetric"
    print(f"  {feat:15s}: skew={sk:>7.2f} ({label})")

# ============================================================
# 5. OUTLIER ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("5. OUTLIER ANALYSIS (IQR Method)")
print("=" * 70)

for feat in features:
    Q1 = df[feat].quantile(0.25)
    Q3 = df[feat].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((df[feat] < lower) | (df[feat] > upper)).sum()
    pct = outliers / len(df) * 100
    print(f"  {feat:15s}: {outliers:>5d} outliers ({pct:>5.1f}%) | Range [{lower:.2f}, {upper:.2f}]")

fig, axes = plt.subplots(2, 4, figsize=(18, 7))
for i, feat in enumerate(features):
    ax = axes[i // 4, i % 4]
    bp = ax.boxplot(df[feat], patch_artist=True, boxprops=dict(facecolor='steelblue', alpha=0.6))
    ax.set_title(feat, fontsize=10)

plt.suptitle('Box Plots — Outlier Visualization', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '03_boxplots.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/03_boxplots.png")

print("\n--- Key Observations ---")
print("  • AveRooms, AveBedrms, Population, AveOccup have extreme right-tail outliers")
print("  • These likely represent unusual block groups (e.g., group quarters, dorms)")
print("  • Will consider clipping or log-transforming in preprocessing")

# ============================================================
# 6. CORRELATION ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("6. CORRELATION ANALYSIS")
print("=" * 70)

corr = df.corr()
print("\n--- Correlation with Target (MedHouseVal) ---")
target_corr = corr['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
for feat, r in target_corr.items():
    strength = "strong" if abs(r) > 0.5 else "moderate" if abs(r) > 0.3 else "weak"
    print(f"  {feat:15s}: r={r:>7.4f} ({strength})")

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8}, vmin=-1, vmax=1)
ax.set_title('Pearson Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '04_correlation_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/04_correlation_matrix.png")

print("\n--- Key Findings ---")
print("  • MedInc has the STRONGEST correlation with target (r≈0.69)")
print("  • Latitude and Longitude show moderate negative correlations (location matters)")
print("  • AveRooms has a weak positive correlation")
print("  • AveBedrms and Population have very weak correlations")
print("  • AveRooms & AveBedrms are highly correlated with each other (r≈0.85) → multicollinearity")

# ============================================================
# 7. FEATURE VS TARGET SCATTER PLOTS
# ============================================================
print("\n" + "=" * 70)
print("7. FEATURE vs TARGET RELATIONSHIPS")
print("=" * 70)

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for i, feat in enumerate(features):
    ax = axes[i // 4, i % 4]
    ax.scatter(df[feat], df['MedHouseVal'], alpha=0.1, s=2, color='steelblue')
    ax.set_xlabel(feat)
    ax.set_ylabel('MedHouseVal')
    ax.set_title(f'{feat} vs Target (r={corr[feat]["MedHouseVal"]:.3f})')

plt.suptitle('Features vs Median House Value', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '05_feature_vs_target.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/05_feature_vs_target.png")

print("\n--- Scatter Plot Observations ---")
print("  • MedInc vs MedHouseVal shows clear positive trend (most predictive)")
print("  • Target is capped at 5.0001 — visible ceiling in MedInc scatter")
print("  • Latitude/Longitude show geographic clusters (coastal = expensive)")
print("  • AveRooms shows weak positive pattern with high-value outliers")
print("  • Population and AveOccup show no clear linear pattern → may need non-linear models")

# ============================================================
# 8. GEOGRAPHIC ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("8. GEOGRAPHIC (SPATIAL) ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
scatter1 = axes[0].scatter(df['Longitude'], df['Latitude'], c=df['MedHouseVal'],
                           cmap='YlOrRd', alpha=0.4, s=2)
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].set_title('House Values by Location')
plt.colorbar(scatter1, ax=axes[0], label='MedHouseVal ($100K)')

scatter2 = axes[1].scatter(df['Longitude'], df['Latitude'], c=df['MedInc'],
                           cmap='YlGn', alpha=0.4, s=2)
axes[1].set_xlabel('Longitude')
axes[1].set_ylabel('Latitude')
axes[1].set_title('Median Income by Location')
plt.colorbar(scatter2, ax=axes[1], label='MedInc ($10K)')

plt.suptitle('Geographic Distribution — California Housing', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '06_geographic_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/06_geographic_analysis.png")

print("\n--- Geographic Observations ---")
print("  • Coastal areas (SF Bay, LA, San Diego) have highest prices")
print("  • Inland/Central Valley has lowest prices")
print("  • Income distribution closely mirrors price distribution")
print("  • Location is a KEY predictor — Latitude & Longitude encode this")

# ============================================================
# 9. PAIRWISE ANALYSIS — TOP FEATURES
# ============================================================
print("\n" + "=" * 70)
print("9. PAIRWISE RELATIONSHIPS — TOP FEATURES")
print("=" * 70)

top_feats = ['MedInc', 'HouseAge', 'AveRooms', 'Latitude', 'Longitude', 'MedHouseVal']
g = sns.pairplot(df[top_feats].sample(3000, random_state=42), 
                 diag_kind='kde', plot_kws={'alpha': 0.3, 's': 10},
                 height=1.8, aspect=1)
g.figure.suptitle('Pairplot — Top Features', y=1.01, fontsize=14, fontweight='bold')
plt.savefig(os.path.join(OUT, 'plots', '07_pairplot.png'), dpi=120, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/07_pairplot.png")

# ============================================================
# 10. INCOME BINS ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("10. INCOME-BASED ANALYSIS")
print("=" * 70)

df['IncBin'] = pd.cut(df['MedInc'], bins=[0, 2, 4, 6, 8, 16], 
                       labels=['<$20K', '$20-40K', '$40-60K', '$60-80K', '>$80K'])

income_analysis = df.groupby('IncBin', observed=True).agg(
    count=('MedHouseVal', 'count'),
    mean_price=('MedHouseVal', 'mean'),
    median_price=('MedHouseVal', 'median'),
    std_price=('MedHouseVal', 'std')
).round(3)
print("\n--- House Values by Income Bracket ---")
print(income_analysis.to_string())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
income_analysis['mean_price'].plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title('Mean House Value by Income Bracket')
axes[0].set_ylabel('MedHouseVal ($100K)')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

income_analysis['count'].plot(kind='bar', ax=axes[1], color='seagreen', edgecolor='white')
axes[1].set_title('Number of Block Groups by Income Bracket')
axes[1].set_ylabel('Count')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'plots', '08_income_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  → Plot saved: plots/08_income_analysis.png")

df.drop('IncBin', axis=1, inplace=True)

# ============================================================
# 11. MULTICOLLINEARITY CHECK
# ============================================================
print("\n" + "=" * 70)
print("11. MULTICOLLINEARITY (VIF)")
print("=" * 70)

from sklearn.preprocessing import StandardScaler
from numpy.linalg import inv

X = df[features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
corr_matrix = np.corrcoef(X_scaled, rowvar=False)
try:
    vif_values = np.diag(inv(corr_matrix))
    print("\n--- Variance Inflation Factors ---")
    for feat, vif in zip(features, vif_values):
        flag = " ⚠ HIGH" if vif > 5 else ""
        print(f"  {feat:15s}: VIF = {vif:.2f}{flag}")
    print("\n  Rule of thumb: VIF > 5 suggests concerning multicollinearity")
    print("  VIF > 10 suggests severe multicollinearity")
except Exception as e:
    print(f"  VIF calculation failed: {e}")

# ============================================================
# 12. SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("12. EDA SUMMARY AND KEY INSIGHTS")
print("=" * 70)

print("""
DATASET SUMMARY:
  • 20,640 census block group records, 8 numeric features, 0 missing values
  • Target: MedHouseVal (median house value, $100K units)
  • Target is CAPPED at 5.0001 ($500K) — 965 records (4.7%)
  • No categorical features — all continuous/numeric

KEY FINDINGS:
  1. MedInc (median income) is BY FAR the strongest predictor (r=0.69)
  2. Location matters hugely — coastal California is 2-3x more expensive
  3. AveRooms and AveBedrms are highly correlated (r=0.85) → multicollinearity
  4. Population and AveOccup have extreme outliers (possible group quarters)
  5. Several features are right-skewed → may benefit from log-transform
  6. Target is right-skewed (skew≈0.98) and capped

PREPROCESSING RECOMMENDATIONS:
  • Handle capped target values (remove or keep — impacts models differently)
  • Log-transform skewed features (AveRooms, AveBedrms, Population, AveOccup)
  • Consider removing or combining AveBedrms with AveRooms (multicollinearity)
  • Feature engineering: rooms-per-bedroom ratio, bedrooms-per-room
  • StandardScaler for linear models; tree models don't need scaling
  • No need for one-hot encoding (all features already numeric)
  
MODELS TO TRY (per project requirements):
  • Linear Regression (OLS) — baseline
  • Polynomial Regression — capture non-linearities
  • Ridge Regression (L2) — handle multicollinearity
  • Lasso Regression (L1) — feature selection
  • Bayesian Ridge Regression
  • Decision Tree Regression
  • Bagging (BaggingRegressor)
  • Random Forest Regression
  • Gradient Boosting Regression
  
EVALUATION METRICS:
  • MAE (Mean Absolute Error) — primary
  • RMSE (Root Mean Squared Error) — penalizes large errors
  • R² (Coefficient of Determination) — variance explained
  • Residual analysis for the best model
""")

print("=" * 70)
print("EDA COMPLETE — All plots saved to plots/ folder")
print("=" * 70)
