"""
==============================================================================
 STEP 02 — PREPROCESSING & FEATURE ENGINEERING
 Housing Price Estimation | AIT511 ML Project-II
==============================================================================
 Input  : california_housing.csv (from Step 01)
 Output : Preprocessed train/test sets, preprocessing pipeline, report
==============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

PLOTS_DIR = 'plots'
MODELS_DIR = 'models'
REPORT_DIR = 'reports'
for d in [PLOTS_DIR, MODELS_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

report_lines = []
def log(msg=''):
    print(msg)
    report_lines.append(msg)

# ──────────────────────────────────────────────────────────────────────────────
log("=" * 70)
log("  STEP 02 — PREPROCESSING & FEATURE ENGINEERING")
log("=" * 70)

# 1. Load data
log("\n" + "━" * 70)
log("1. LOADING DATA")
log("━" * 70)
df = pd.read_csv('california_housing.csv')
log(f"  Loaded {len(df)} records, {df.shape[1]} columns")
log(f"  Columns: {list(df.columns)}")

# 2. Handle capped target values
log("\n" + "━" * 70)
log("2. HANDLING CAPPED TARGET VALUES")
log("━" * 70)
capped_count = (df['MedHouseVal'] >= 5.0).sum()
log(f"  Capped records (MedHouseVal >= 5.0): {capped_count} ({100*capped_count/len(df):.1f}%)")
log(f"  Decision: KEEP all records (removing would bias model against high-value areas)")
log(f"  Note: This ceiling effect may slightly depress R² for high predictions")

# 3. Outlier clipping
log("\n" + "━" * 70)
log("3. OUTLIER CLIPPING")
log("━" * 70)

before_stats = {}
clip_rules = {
    'AveRooms': (0, 20),      # Max realistic ~20 rooms/household
    'AveBedrms': (0, 5),       # Max realistic ~5 bedrooms/household
    'AveOccup': (0, 10),       # Max realistic ~10 people/household
    'Population': (0, 10000),  # Clip extreme populations
}

for col, (lo, hi) in clip_rules.items():
    before_count = ((df[col] < lo) | (df[col] > hi)).sum()
    before_stats[col] = before_count
    df[col] = df[col].clip(lower=lo, upper=hi)
    log(f"  {col:15s}: clipped to [{lo}, {hi}] — {before_count} values affected")

log(f"\n  Total records after clipping: {len(df)} (no rows removed, values capped)")

# 4. Feature engineering
log("\n" + "━" * 70)
log("4. FEATURE ENGINEERING")
log("━" * 70)

df['BedroomRatio'] = df['AveBedrms'] / df['AveRooms']
log(f"  ✔ BedroomRatio = AveBedrms / AveRooms  (mean={df['BedroomRatio'].mean():.4f})")

df['RoomsPerPerson'] = df['AveRooms'] / df['AveOccup']
log(f"  ✔ RoomsPerPerson = AveRooms / AveOccup  (mean={df['RoomsPerPerson'].mean():.4f})")

df['PopPerHousehold'] = df['Population'] / df['AveOccup']
df['PopPerHousehold'] = df['PopPerHousehold'].clip(upper=5000)
log(f"  ✔ PopPerHousehold = Population / AveOccup  (mean={df['PopPerHousehold'].mean():.1f})")

df['IncomePerRoom'] = df['MedInc'] / df['AveRooms']
log(f"  ✔ IncomePerRoom = MedInc / AveRooms  (mean={df['IncomePerRoom'].mean():.4f})")

# Handle any infinities from division
df.replace([np.inf, -np.inf], np.nan, inplace=True)
nan_count = df.isna().sum().sum()
if nan_count > 0:
    log(f"\n  ⚠ {nan_count} NaN/Inf values created — filling with column medians")
    df.fillna(df.median(), inplace=True)
else:
    log(f"\n  ✔ No NaN/Inf values created")

log(f"\n  Final feature count: {df.shape[1] - 1} features + 1 target")
log(f"  Features: {[c for c in df.columns if c != 'MedHouseVal']}")

# 5. Log-transform skewed features
log("\n" + "━" * 70)
log("5. LOG-TRANSFORM SKEWED FEATURES")
log("━" * 70)

skewed_cols = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup']
for col in skewed_cols:
    skew_before = df[col].skew()
    df[f'Log_{col}'] = np.log1p(df[col])
    skew_after = df[f'Log_{col}'].skew()
    log(f"  {col:15s}: skew {skew_before:8.2f} → Log_{col} skew {skew_after:6.2f}")

log(f"\n  Added 4 log-transformed features")
log(f"  Total features now: {df.shape[1] - 1}")

# 6. Separate features and target
log("\n" + "━" * 70)
log("6. TRAIN/TEST SPLIT")
log("━" * 70)

target = 'MedHouseVal'
X = df.drop(columns=[target])
y = df[target]

# Select final feature set (use log-transformed versions instead of originals for skewed)
drop_original_skewed = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup']
feature_cols = [c for c in X.columns if c not in drop_original_skewed]
X = X[feature_cols]

log(f"  Final feature set ({len(feature_cols)} features):")
for i, col in enumerate(feature_cols, 1):
    log(f"    {i:2d}. {col}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
log(f"\n  Train set: {X_train.shape[0]} records ({100*X_train.shape[0]/len(X):.0f}%)")
log(f"  Test set : {X_test.shape[0]} records ({100*X_test.shape[0]/len(X):.0f}%)")
log(f"  Random state: 42")

# 7. Scaling
log("\n" + "━" * 70)
log("7. STANDARD SCALING")
log("━" * 70)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_cols,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=feature_cols,
    index=X_test.index
)

log(f"  StandardScaler fitted on training set, applied to both train and test")
log(f"\n  Scaled feature means (should be ~0):")
for col in feature_cols[:5]:
    log(f"    {col:20s}: mean={X_train_scaled[col].mean():.6f}, std={X_train_scaled[col].std():.4f}")
log(f"    ... ({len(feature_cols)-5} more features)")

# 8. Visualize preprocessed data
log("\n" + "━" * 70)
log("8. POST-PREPROCESSING VISUALIZATIONS")
log("━" * 70)

# 8a. Correlation of new features with target
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
new_features = ['BedroomRatio', 'RoomsPerPerson', 'PopPerHousehold', 'IncomePerRoom']
for ax, feat in zip(axes.ravel(), new_features):
    ax.scatter(df[feat], df[target], alpha=0.1, s=5, color='steelblue')
    corr = df[feat].corr(df[target])
    ax.set_xlabel(feat, fontsize=10)
    ax.set_ylabel('MedHouseVal', fontsize=10)
    ax.set_title(f'{feat} vs Target (r={corr:.3f})', fontsize=11)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/09_engineered_features_vs_target.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  → Plot saved: {PLOTS_DIR}/09_engineered_features_vs_target.png")

# 8b. Before vs after log-transform
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for i, col in enumerate(skewed_cols):
    axes[0, i].hist(df[col], bins=50, color='coral', edgecolor='white', alpha=0.8)
    axes[0, i].set_title(f'{col}\n(Original)', fontsize=10)
    axes[0, i].set_ylabel('Count')
    axes[1, i].hist(df[f'Log_{col}'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    axes[1, i].set_title(f'Log_{col}\n(Log-transformed)', fontsize=10)
    axes[1, i].set_ylabel('Count')
plt.suptitle('Before vs After Log-Transform', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/10_log_transform_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  → Plot saved: {PLOTS_DIR}/10_log_transform_comparison.png")

# 8c. Correlation matrix of final features
fig, ax = plt.subplots(figsize=(14, 11))
corr_matrix = X_train.corrwith(y_train).sort_values(ascending=False)
colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in corr_matrix.values]
bars = ax.barh(range(len(corr_matrix)), corr_matrix.values, color=colors, edgecolor='white')
ax.set_yticks(range(len(corr_matrix)))
ax.set_yticklabels(corr_matrix.index, fontsize=9)
ax.set_xlabel('Pearson Correlation with MedHouseVal', fontsize=11)
ax.set_title('Final Feature Correlations with Target', fontsize=13, fontweight='bold')
ax.axvline(x=0, color='black', linewidth=0.5)
ax.grid(axis='x', alpha=0.3)
for i, v in enumerate(corr_matrix.values):
    ax.text(v + (0.01 if v >= 0 else -0.01), i, f'{v:.3f}',
            va='center', ha='left' if v >= 0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/11_final_feature_correlations.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  → Plot saved: {PLOTS_DIR}/11_final_feature_correlations.png")

# 9. Save preprocessed data and pipeline
log("\n" + "━" * 70)
log("9. SAVING PREPROCESSED DATA & PIPELINE")
log("━" * 70)

X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)
X_train_scaled.to_csv('X_train_scaled.csv', index=False)
X_test_scaled.to_csv('X_test_scaled.csv', index=False)
log(f"  ✔ X_train.csv          ({X_train.shape})")
log(f"  ✔ X_test.csv           ({X_test.shape})")
log(f"  ✔ y_train.csv          ({y_train.shape[0]} values)")
log(f"  ✔ y_test.csv           ({y_test.shape[0]} values)")
log(f"  ✔ X_train_scaled.csv   (StandardScaler applied)")
log(f"  ✔ X_test_scaled.csv    (StandardScaler applied)")

joblib.dump(scaler, f'{MODELS_DIR}/scaler.pkl')
log(f"  ✔ {MODELS_DIR}/scaler.pkl (StandardScaler pipeline)")

joblib.dump(feature_cols, f'{MODELS_DIR}/feature_cols.pkl')
log(f"  ✔ {MODELS_DIR}/feature_cols.pkl (feature names list)")

# 10. Summary statistics of final dataset
log("\n" + "━" * 70)
log("10. FINAL DATASET SUMMARY")
log("━" * 70)

log(f"\n  {'Feature':<25s} {'Mean':>10s} {'Std':>10s} {'Min':>10s} {'Max':>10s}")
log(f"  {'─'*25} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")
for col in feature_cols:
    log(f"  {col:<25s} {X_train[col].mean():>10.3f} {X_train[col].std():>10.3f} "
        f"{X_train[col].min():>10.3f} {X_train[col].max():>10.3f}")

log(f"\n  Target (y_train):")
log(f"    Mean  : {y_train.mean():.4f} (${y_train.mean()*100000:,.0f})")
log(f"    Median: {y_train.median():.4f} (${y_train.median()*100000:,.0f})")
log(f"    Std   : {y_train.std():.4f}")

log("\n" + "=" * 70)
log("  PREPROCESSING COMPLETE")
log("=" * 70)
log(f"\n  Next step: 03_Model_Training_and_Comparison.py")

# Save report
report_path = f'{REPORT_DIR}/02_Preprocessing_Report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
log(f"\n  Report saved: {report_path}")
