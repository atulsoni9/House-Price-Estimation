"""
==============================================================================
 STEP 03 — MODEL TRAINING & COMPARISON
 Housing Price Estimation | AIT511 ML Project-II
==============================================================================
 Input  : X_train/test.csv, X_train/test_scaled.csv, y_train/test.csv
 Output : Trained models, comparison table, residual plots, report
==============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression, Ridge, Lasso, BayesianRidge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (BaggingRegressor, RandomForestRegressor,
                               GradientBoostingRegressor)
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score)
from sklearn.pipeline import Pipeline
import statsmodels.api as sm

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
log("  STEP 03 - MODEL TRAINING & COMPARISON")
log("=" * 70)

# 1. Load preprocessed data
log("\n" + "-" * 70)
log("1. LOADING PREPROCESSED DATA")
log("-" * 70)

X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
X_train_scaled = pd.read_csv('X_train_scaled.csv')
X_test_scaled = pd.read_csv('X_test_scaled.csv')
y_train = pd.read_csv('y_train.csv').squeeze()
y_test = pd.read_csv('y_test.csv').squeeze()

log(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")
log(f"  Test : {X_test.shape[0]} samples, {X_test.shape[1]} features")
log(f"  Features: {list(X_train.columns)}")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Define models
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("2. MODEL DEFINITIONS")
log("-" * 70)

models = {
    '1. OLS (statsmodels)': None,
    '2. Linear Regression': LinearRegression(),
    '3. Polynomial Reg (deg=2)': Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)),
        ('lr', LinearRegression())
    ]),
    '4. Ridge Regression': Ridge(alpha=1.0, random_state=42),
    '5. Lasso Regression': Lasso(alpha=0.001, random_state=42, max_iter=10000),
    '6. Bayesian Ridge': BayesianRidge(),
    '7. Decision Tree': DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=42),
    '8. Bagging Regressor': BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=10),
        n_estimators=50, random_state=42, n_jobs=-1
    ),
    '9. Random Forest': RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_leaf=3,
        random_state=42, n_jobs=-1
    ),
    '10. Gradient Boosting': GradientBoostingRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.1,
        min_samples_leaf=5, random_state=42
    ),
}

for name in models:
    log(f"  - {name}")
log(f"\n  Total models: {len(models)}")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Train and evaluate each model
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("3. TRAINING & EVALUATION")
log("-" * 70)

results = []
trained_models = {}

for name, model in models.items():
    log(f"\n  --- {name} ---")
    t0 = time.time()

    if 'OLS' in name:
        X_sm = sm.add_constant(X_train_scaled)
        ols_model = sm.OLS(y_train, X_sm).fit()
        y_pred_train = ols_model.predict(X_sm)
        X_sm_test = sm.add_constant(X_test_scaled)
        y_pred_test = ols_model.predict(X_sm_test)
        trained_models[name] = ols_model

        log(f"    R-squared (OLS) : {ols_model.rsquared:.4f}")
        log(f"    Adj R-squared   : {ols_model.rsquared_adj:.4f}")
        log(f"    F-statistic     : {ols_model.fvalue:.1f}")
        log(f"    AIC             : {ols_model.aic:.1f}")
        log(f"    BIC             : {ols_model.bic:.1f}")

        sig_features = ols_model.pvalues[ols_model.pvalues < 0.05]
        log(f"    Significant features (p<0.05): {len(sig_features)-1}/{X_train.shape[1]}")

    elif 'Polynomial' in name:
        model.fit(X_train_scaled, y_train)
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        trained_models[name] = model
        n_poly = model.named_steps['poly'].get_feature_names_out()
        log(f"    Polynomial features generated: {len(n_poly)}")

    elif any(t in name for t in ['Linear', 'Ridge', 'Lasso', 'Bayesian']):
        model.fit(X_train_scaled, y_train)
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        trained_models[name] = model

        if hasattr(model, 'coef_'):
            top_coefs = sorted(zip(X_train.columns, np.abs(model.coef_)),
                             key=lambda x: x[1], reverse=True)[:5]
            log(f"    Top features by |coef|:")
            for feat, coef in top_coefs:
                log(f"      {feat:25s}: {coef:.4f}")

        if 'Lasso' in name:
            zero_coefs = np.sum(np.abs(model.coef_) < 1e-6)
            log(f"    Features zeroed by L1: {zero_coefs}/{X_train.shape[1]}")

    else:
        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        trained_models[name] = model

        if hasattr(model, 'feature_importances_'):
            importances = sorted(zip(X_train.columns, model.feature_importances_),
                                key=lambda x: x[1], reverse=True)[:5]
            log(f"    Top features by importance:")
            for feat, imp in importances:
                log(f"      {feat:25s}: {imp:.4f}")

    elapsed = time.time() - t0

    mae_train = mean_absolute_error(y_train, y_pred_train)
    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    r2_train = r2_score(y_train, y_pred_train)

    mae_test = mean_absolute_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2_test = r2_score(y_test, y_pred_test)

    log(f"    Train : MAE={mae_train:.4f}, RMSE={rmse_train:.4f}, R2={r2_train:.4f}")
    log(f"    Test  : MAE={mae_test:.4f}, RMSE={rmse_test:.4f}, R2={r2_test:.4f}")
    log(f"    Time  : {elapsed:.2f}s")

    overfit = r2_train - r2_test
    if overfit > 0.05:
        log(f"    WARNING: Possible overfitting (R2 gap = {overfit:.4f})")

    results.append({
        'Model': name,
        'MAE_Train': mae_train,
        'RMSE_Train': rmse_train,
        'R2_Train': r2_train,
        'MAE_Test': mae_test,
        'RMSE_Test': rmse_test,
        'R2_Test': r2_test,
        'Time_s': elapsed,
        'y_pred_test': y_pred_test,
    })

# ──────────────────────────────────────────────────────────────────────────────
# 4. Comparison table
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("4. MODEL COMPARISON TABLE")
log("-" * 70)

results_df = pd.DataFrame(results)
display_cols = ['Model', 'MAE_Train', 'MAE_Test', 'RMSE_Train', 'RMSE_Test', 'R2_Train', 'R2_Test', 'Time_s']
table = results_df[display_cols].sort_values('R2_Test', ascending=False)

log(f"\n  {'Model':<30s} {'MAE_Test':>9s} {'RMSE_Test':>10s} {'R2_Test':>8s} {'R2_Train':>9s} {'Time':>6s}")
log(f"  {'='*30} {'='*9} {'='*10} {'='*8} {'='*9} {'='*6}")
for _, row in table.iterrows():
    log(f"  {row['Model']:<30s} {row['MAE_Test']:>9.4f} {row['RMSE_Test']:>10.4f} "
        f"{row['R2_Test']:>8.4f} {row['R2_Train']:>9.4f} {row['Time_s']:>5.1f}s")

best_model_name = table.iloc[0]['Model']
best_r2 = table.iloc[0]['R2_Test']
best_mae = table.iloc[0]['MAE_Test']
log(f"\n  BEST MODEL: {best_model_name}")
log(f"  Best Test R2: {best_r2:.4f}, Best Test MAE: {best_mae:.4f} (${best_mae*100000:,.0f})")

# ──────────────────────────────────────────────────────────────────────────────
# 5. Visualizations
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("5. GENERATING VISUALIZATIONS")
log("-" * 70)

# 5a. Model comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
model_names = [r['Model'].split('. ', 1)[1] for r in results]

metrics = [('MAE_Test', 'Mean Absolute Error (Test)', '#e74c3c'),
           ('RMSE_Test', 'Root Mean Squared Error (Test)', '#3498db'),
           ('R2_Test', 'R-squared (Test)', '#2ecc71')]

for ax, (col, title, color) in zip(axes, metrics):
    vals = [r[col] for r in results]
    bars = ax.barh(range(len(model_names)), vals, color=color, alpha=0.8, edgecolor='white')
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(model_names, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/12_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/12_model_comparison.png")

# 5b. Actual vs Predicted for top 4 models
top4_indices = table.index[:4]
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, idx in zip(axes.ravel(), top4_indices):
    r = results[idx]
    name_short = r['Model'].split('. ', 1)[1]
    y_pred = r['y_pred_test']
    ax.scatter(y_test, y_pred, alpha=0.15, s=10, color='steelblue')
    ax.plot([0, 5.5], [0, 5.5], 'r--', linewidth=1.5, label='Perfect Prediction')
    ax.set_xlabel('Actual MedHouseVal', fontsize=10)
    ax.set_ylabel('Predicted MedHouseVal', fontsize=10)
    ax.set_title(f'{name_short}\nR2={r["R2_Test"]:.4f}, MAE={r["MAE_Test"]:.4f}',
                fontsize=11, fontweight='bold')
    ax.set_xlim(0, 5.5)
    ax.set_ylim(0, 5.5)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/13_actual_vs_predicted.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/13_actual_vs_predicted.png")

# 5c. Residual plots for top 4
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
for ax, idx in zip(axes.ravel(), top4_indices):
    r = results[idx]
    name_short = r['Model'].split('. ', 1)[1]
    residuals = y_test.values - r['y_pred_test']
    ax.scatter(r['y_pred_test'], residuals, alpha=0.15, s=10, color='coral')
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_xlabel('Predicted MedHouseVal', fontsize=10)
    ax.set_ylabel('Residual (Actual - Predicted)', fontsize=10)
    ax.set_title(f'{name_short} — Residuals', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/14_residual_plots.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/14_residual_plots.png")

# 5d. Feature importance (best tree-based model)
best_tree_name = None
best_tree_model = None
for name in ['10. Gradient Boosting', '9. Random Forest', '8. Bagging Regressor', '7. Decision Tree']:
    if name in trained_models and hasattr(trained_models[name], 'feature_importances_'):
        best_tree_name = name
        best_tree_model = trained_models[name]
        break

if best_tree_model is not None:
    importances = best_tree_model.feature_importances_
    feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feat_imp)))
    ax.barh(range(len(feat_imp)), feat_imp.values, color=colors, edgecolor='white')
    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels(feat_imp.index, fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=11)
    ax.set_title(f'Feature Importance — {best_tree_name.split(". ", 1)[1]}',
                fontsize=13, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    for i, v in enumerate(feat_imp.values):
        ax.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{PLOTS_DIR}/15_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    log(f"  -> Plot saved: {PLOTS_DIR}/15_feature_importance.png")

# 5e. Training time comparison
fig, ax = plt.subplots(figsize=(10, 6))
times = [r['Time_s'] for r in results]
ax.barh(range(len(model_names)), times, color='#9b59b6', alpha=0.8, edgecolor='white')
ax.set_yticks(range(len(model_names)))
ax.set_yticklabels(model_names, fontsize=9)
ax.set_xlabel('Training Time (seconds)', fontsize=11)
ax.set_title('Model Training Time Comparison', fontsize=13, fontweight='bold')
ax.grid(axis='x', alpha=0.3)
for i, v in enumerate(times):
    ax.text(v + 0.01, i, f'{v:.2f}s', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/16_training_time.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/16_training_time.png")

# ──────────────────────────────────────────────────────────────────────────────
# 6. Save best model
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("6. SAVING BEST MODEL")
log("-" * 70)

best_model = trained_models[best_model_name]
joblib.dump(best_model, f'{MODELS_DIR}/best_model.pkl')
log(f"  Saved: {MODELS_DIR}/best_model.pkl ({best_model_name})")

for name, model in trained_models.items():
    safe_name = name.split('. ', 1)[1].replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(model, f'{MODELS_DIR}/{safe_name}.pkl')
log(f"  Saved all {len(trained_models)} models to {MODELS_DIR}/")

results_df[display_cols].to_csv(f'{REPORT_DIR}/model_comparison.csv', index=False)
log(f"  Saved: {REPORT_DIR}/model_comparison.csv")

# ──────────────────────────────────────────────────────────────────────────────
# 7. Cross-validation for top 3 models
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "-" * 70)
log("7. 5-FOLD CROSS-VALIDATION (Top 3 Models)")
log("-" * 70)

top3_names = list(table['Model'].values[:3])
for name in top3_names:
    model_obj = models[name]
    if model_obj is None:
        log(f"  {name}: Skipped (OLS/statsmodels)")
        continue

    is_linear = any(t in name for t in ['Linear', 'Ridge', 'Lasso', 'Bayesian', 'Polynomial'])
    X_cv = X_train_scaled if is_linear else X_train

    cv_scores = cross_val_score(model_obj, X_cv, y_train, cv=5,
                                 scoring='r2', n_jobs=-1)
    cv_mae = -cross_val_score(model_obj, X_cv, y_train, cv=5,
                               scoring='neg_mean_absolute_error', n_jobs=-1)

    log(f"\n  {name}:")
    log(f"    CV R2 scores : {cv_scores}")
    log(f"    CV R2 mean   : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    log(f"    CV MAE mean  : {cv_mae.mean():.4f} (+/- {cv_mae.std():.4f})")

# ──────────────────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────────────────
log("\n" + "=" * 70)
log("  MODEL TRAINING COMPLETE")
log("=" * 70)
log(f"\n  Models trained : {len(models)}")
log(f"  Best model     : {best_model_name}")
log(f"  Best Test R2   : {best_r2:.4f}")
log(f"  Best Test MAE  : {best_mae:.4f} (${best_mae*100000:,.0f})")
log(f"\n  Next step: 04_Unsupervised_Learning.py")

report_path = f'{REPORT_DIR}/03_Model_Training_Report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
log(f"\n  Report saved: {report_path}")
