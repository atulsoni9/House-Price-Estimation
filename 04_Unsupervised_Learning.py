"""
==============================================================================
 STEP 04 — UNSUPERVISED LEARNING (PCA/SVD + K-Means/GMM)
 Housing Price Estimation | AIT511 ML Project-II
==============================================================================
 Input  : X_train/test_scaled.csv, y_train/test.csv
 Output : PCA/SVD analysis, clustering results, plots, report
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
import warnings
warnings.filterwarnings('ignore')

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler

PLOTS_DIR = 'plots'
MODELS_DIR = 'models'
REPORT_DIR = 'reports'
for d in [PLOTS_DIR, MODELS_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

report_lines = []
def log(msg=''):
    print(msg)
    report_lines.append(msg)

log("=" * 70)
log("  STEP 04 - UNSUPERVISED LEARNING")
log("=" * 70)

# 1. Load data
log("\n" + "-" * 70)
log("1. LOADING DATA")
log("-" * 70)

X_train_scaled = pd.read_csv('X_train_scaled.csv')
X_test_scaled = pd.read_csv('X_test_scaled.csv')
X_train = pd.read_csv('X_train.csv')
y_train = pd.read_csv('y_train.csv').squeeze()
y_test = pd.read_csv('y_test.csv').squeeze()

log(f"  Train: {X_train_scaled.shape}")
log(f"  Features: {list(X_train_scaled.columns)}")

# ══════════════════════════════════════════════════════════════════════════════
# PART A: DIMENSIONALITY REDUCTION
# ══════════════════════════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("  PART A: DIMENSIONALITY REDUCTION (PCA + SVD)")
log("=" * 70)

# 2. PCA — Full analysis
log("\n" + "-" * 70)
log("2. PRINCIPAL COMPONENT ANALYSIS (PCA)")
log("-" * 70)

pca_full = PCA(n_components=X_train_scaled.shape[1], random_state=42)
X_train_pca_full = pca_full.fit_transform(X_train_scaled)

log(f"\n  Explained Variance Ratio per Component:")
log(f"  {'PC':>5s}  {'Var Ratio':>10s}  {'Cumulative':>10s}  {'Bar':}")
log(f"  {'-'*5}  {'-'*10}  {'-'*10}  {'-'*30}")
cumvar = 0
for i, (var, cum) in enumerate(zip(pca_full.explained_variance_ratio_,
                                     np.cumsum(pca_full.explained_variance_ratio_))):
    bar = '#' * int(var * 100)
    log(f"  PC{i+1:>2d}  {var:>10.4f}  {cum:>10.4f}  {bar}")

n_95 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.95) + 1
n_90 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.90) + 1
log(f"\n  Components for 90% variance: {n_90}")
log(f"  Components for 95% variance: {n_95}")

# PCA component loadings
log(f"\n  PCA Component Loadings (top 3 PCs):")
loadings = pd.DataFrame(pca_full.components_[:3].T,
                        index=X_train_scaled.columns,
                        columns=['PC1', 'PC2', 'PC3'])
log(f"  {'Feature':<25s}  {'PC1':>8s}  {'PC2':>8s}  {'PC3':>8s}")
log(f"  {'-'*25}  {'-'*8}  {'-'*8}  {'-'*8}")
for feat in loadings.index:
    log(f"  {feat:<25s}  {loadings.loc[feat,'PC1']:>8.4f}  "
        f"{loadings.loc[feat,'PC2']:>8.4f}  {loadings.loc[feat,'PC3']:>8.4f}")

# 3. SVD — Comparison
log("\n" + "-" * 70)
log("3. TRUNCATED SVD (alternative to PCA)")
log("-" * 70)

svd = TruncatedSVD(n_components=X_train_scaled.shape[1]-1, random_state=42)
X_train_svd = svd.fit_transform(X_train_scaled)

log(f"\n  SVD Explained Variance Ratio:")
log(f"  {'SV':>5s}  {'Var Ratio':>10s}  {'Cumulative':>10s}")
log(f"  {'-'*5}  {'-'*10}  {'-'*10}")
for i, (var, cum) in enumerate(zip(svd.explained_variance_ratio_,
                                     np.cumsum(svd.explained_variance_ratio_))):
    log(f"  SV{i+1:>2d}  {var:>10.4f}  {cum:>10.4f}")

log(f"\n  PCA vs SVD comparison:")
log(f"    PCA total variance explained (all): {sum(pca_full.explained_variance_ratio_):.4f}")
log(f"    SVD total variance explained ({svd.n_components}):  {sum(svd.explained_variance_ratio_):.4f}")
log(f"    Both are equivalent for centered data (StandardScaler centers data)")

# 4. PCA visualizations
log("\n" + "-" * 70)
log("4. PCA VISUALIZATIONS")
log("-" * 70)

# 4a. Scree plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, len(pca_full.explained_variance_ratio_)+1),
            pca_full.explained_variance_ratio_, color='steelblue', alpha=0.8, label='Individual')
axes[0].plot(range(1, len(pca_full.explained_variance_ratio_)+1),
             np.cumsum(pca_full.explained_variance_ratio_), 'ro-', linewidth=2, label='Cumulative')
axes[0].axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% threshold')
axes[0].axhline(y=0.90, color='orange', linestyle='--', alpha=0.7, label='90% threshold')
axes[0].set_xlabel('Principal Component', fontsize=11)
axes[0].set_ylabel('Variance Explained', fontsize=11)
axes[0].set_title('PCA Scree Plot', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].grid(axis='y', alpha=0.3)

# 4b. 2D PCA scatter colored by target
sc = axes[1].scatter(X_train_pca_full[:, 0], X_train_pca_full[:, 1],
                     c=y_train, cmap='RdYlGn', alpha=0.3, s=5)
axes[1].set_xlabel(f'PC1 ({pca_full.explained_variance_ratio_[0]:.1%} variance)', fontsize=11)
axes[1].set_ylabel(f'PC2 ({pca_full.explained_variance_ratio_[1]:.1%} variance)', fontsize=11)
axes[1].set_title('PCA: 2D Projection (colored by House Price)', fontsize=13, fontweight='bold')
plt.colorbar(sc, ax=axes[1], label='MedHouseVal ($100K)')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/17_pca_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/17_pca_analysis.png")

# 4c. PCA loadings heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(loadings, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
            ax=ax, linewidths=0.5)
ax.set_title('PCA Component Loadings (Top 3 PCs)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/18_pca_loadings.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/18_pca_loadings.png")

# ══════════════════════════════════════════════════════════════════════════════
# PART B: CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
log("\n" + "=" * 70)
log("  PART B: CLUSTERING (K-Means + GMM)")
log("=" * 70)

# Use PCA-reduced data (first 6 components = ~90% variance)
n_pca = max(n_90, 6)
pca_reduce = PCA(n_components=n_pca, random_state=42)
X_train_pca = pca_reduce.fit_transform(X_train_scaled)
X_test_pca = pca_reduce.transform(X_test_scaled)
log(f"\n  Using PCA-reduced data: {n_pca} components ({sum(pca_reduce.explained_variance_ratio_):.1%} variance)")

# 5. K-Means — Elbow method
log("\n" + "-" * 70)
log("5. K-MEANS CLUSTERING")
log("-" * 70)

k_range = range(2, 11)
inertias = []
silhouette_scores_km = []
ch_scores_km = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = km.fit_predict(X_train_pca)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_train_pca, labels, sample_size=5000, random_state=42)
    ch = calinski_harabasz_score(X_train_pca, labels)
    silhouette_scores_km.append(sil)
    ch_scores_km.append(ch)
    log(f"  K={k:2d}: Inertia={km.inertia_:>12.0f}, Silhouette={sil:.4f}, CH={ch:.0f}")

best_k_sil = k_range[np.argmax(silhouette_scores_km)]
log(f"\n  Best K by Silhouette: {best_k_sil} (score={max(silhouette_scores_km):.4f})")

# Final K-Means with best K
km_final = KMeans(n_clusters=best_k_sil, random_state=42, n_init=10)
km_labels_train = km_final.fit_predict(X_train_pca)
km_labels_test = km_final.predict(X_test_pca)

log(f"\n  Cluster Distribution (K={best_k_sil}):")
for c in range(best_k_sil):
    mask = km_labels_train == c
    count = mask.sum()
    mean_price = y_train[mask].mean()
    log(f"    Cluster {c}: {count:>5d} records ({100*count/len(y_train):.1f}%), "
        f"Mean Price=${mean_price*100000:>10,.0f}")

# 6. GMM
log("\n" + "-" * 70)
log("6. GAUSSIAN MIXTURE MODEL (GMM)")
log("-" * 70)

bic_scores = []
aic_scores = []
silhouette_scores_gmm = []

for k in k_range:
    gmm = GaussianMixture(n_components=k, random_state=42, covariance_type='full', max_iter=200)
    gmm.fit(X_train_pca)
    labels = gmm.predict(X_train_pca)
    bic_scores.append(gmm.bic(X_train_pca))
    aic_scores.append(gmm.aic(X_train_pca))
    sil = silhouette_score(X_train_pca, labels, sample_size=5000, random_state=42)
    silhouette_scores_gmm.append(sil)
    log(f"  K={k:2d}: BIC={gmm.bic(X_train_pca):>12.0f}, AIC={gmm.aic(X_train_pca):>12.0f}, Silhouette={sil:.4f}")

best_k_gmm_bic = k_range[np.argmin(bic_scores)]
log(f"\n  Best K by BIC: {best_k_gmm_bic}")

gmm_final = GaussianMixture(n_components=best_k_gmm_bic, random_state=42, covariance_type='full')
gmm_final.fit(X_train_pca)
gmm_labels_train = gmm_final.predict(X_train_pca)
gmm_proba_train = gmm_final.predict_proba(X_train_pca)

log(f"\n  GMM Cluster Distribution (K={best_k_gmm_bic}):")
for c in range(best_k_gmm_bic):
    mask = gmm_labels_train == c
    count = mask.sum()
    mean_price = y_train[mask].mean()
    log(f"    Cluster {c}: {count:>5d} records ({100*count/len(y_train):.1f}%), "
        f"Mean Price=${mean_price*100000:>10,.0f}")

# 7. Clustering visualizations
log("\n" + "-" * 70)
log("7. CLUSTERING VISUALIZATIONS")
log("-" * 70)

# 7a. Elbow + Silhouette for K-Means
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(list(k_range), inertias, 'bo-', linewidth=2)
axes[0].set_xlabel('K (Number of Clusters)', fontsize=11)
axes[0].set_ylabel('Inertia', fontsize=11)
axes[0].set_title('K-Means: Elbow Method', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_range), silhouette_scores_km, 'ro-', linewidth=2, label='K-Means')
axes[1].plot(list(k_range), silhouette_scores_gmm, 'g^-', linewidth=2, label='GMM')
axes[1].set_xlabel('K (Number of Clusters)', fontsize=11)
axes[1].set_ylabel('Silhouette Score', fontsize=11)
axes[1].set_title('Silhouette Score Comparison', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

axes[2].plot(list(k_range), bic_scores, 'ms-', linewidth=2, label='BIC')
axes[2].plot(list(k_range), aic_scores, 'c^-', linewidth=2, label='AIC')
axes[2].set_xlabel('K (Number of Clusters)', fontsize=11)
axes[2].set_ylabel('Score', fontsize=11)
axes[2].set_title('GMM: BIC/AIC Scores', fontsize=13, fontweight='bold')
axes[2].legend(fontsize=10)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/19_clustering_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/19_clustering_metrics.png")

# 7b. Cluster visualization in PCA space
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

colors_km = plt.cm.Set1(km_labels_train / max(1, best_k_sil - 1))
axes[0].scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=km_labels_train,
                cmap='Set1', alpha=0.3, s=5)
centroids = km_final.cluster_centers_
axes[0].scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=200,
                edgecolor='white', linewidth=2, label='Centroids')
axes[0].set_xlabel(f'PC1', fontsize=11)
axes[0].set_ylabel(f'PC2', fontsize=11)
axes[0].set_title(f'K-Means (K={best_k_sil}) in PCA Space', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

axes[1].scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=gmm_labels_train,
                cmap='Set1', alpha=0.3, s=5)
axes[1].set_xlabel(f'PC1', fontsize=11)
axes[1].set_ylabel(f'PC2', fontsize=11)
axes[1].set_title(f'GMM (K={best_k_gmm_bic}) in PCA Space', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/20_cluster_scatter.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/20_cluster_scatter.png")

# 7c. Cluster vs Price distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
cluster_df_km = pd.DataFrame({'Cluster': km_labels_train, 'Price': y_train})
cluster_df_gmm = pd.DataFrame({'Cluster': gmm_labels_train, 'Price': y_train})

for ax, cdf, title in [(axes[0], cluster_df_km, f'K-Means (K={best_k_sil})'),
                        (axes[1], cluster_df_gmm, f'GMM (K={best_k_gmm_bic})')]:
    cdf.boxplot(column='Price', by='Cluster', ax=ax)
    ax.set_title(f'{title} — Price by Cluster', fontsize=12, fontweight='bold')
    ax.set_xlabel('Cluster', fontsize=11)
    ax.set_ylabel('MedHouseVal ($100K)', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.sca(ax)
    plt.title(f'{title} - Price by Cluster', fontsize=12, fontweight='bold')

plt.suptitle('')
plt.tight_layout()
plt.savefig(f'{PLOTS_DIR}/21_cluster_price_dist.png', dpi=150, bbox_inches='tight')
plt.close()
log(f"  -> Plot saved: {PLOTS_DIR}/21_cluster_price_dist.png")

# 8. Save clustering models
log("\n" + "-" * 70)
log("8. SAVING UNSUPERVISED MODELS")
log("-" * 70)

joblib.dump(pca_reduce, f'{MODELS_DIR}/pca_model.pkl')
joblib.dump(km_final, f'{MODELS_DIR}/kmeans_model.pkl')
joblib.dump(gmm_final, f'{MODELS_DIR}/gmm_model.pkl')
log(f"  Saved: pca_model.pkl, kmeans_model.pkl, gmm_model.pkl")

# 9. Cluster profiling
log("\n" + "-" * 70)
log("9. CLUSTER PROFILING (K-Means)")
log("-" * 70)

X_with_cluster = X_train.copy()
X_with_cluster['Cluster'] = km_labels_train
X_with_cluster['Price'] = y_train.values

log(f"\n  Mean Feature Values by Cluster:")
profile = X_with_cluster.groupby('Cluster').mean()
display_feats = ['MedInc', 'HouseAge', 'Latitude', 'Longitude', 'RoomsPerPerson', 'Price']

header = f"  {'Cluster':>8s}"
for f in display_feats:
    header += f"  {f:>15s}"
log(header)

for c in range(best_k_sil):
    line = f"  {c:>8d}"
    for f in display_feats:
        line += f"  {profile.loc[c, f]:>15.3f}"
    log(line)

# Summary
log("\n" + "=" * 70)
log("  UNSUPERVISED LEARNING COMPLETE")
log("=" * 70)
log(f"\n  PCA: {n_pca} components capture {sum(pca_reduce.explained_variance_ratio_):.1%} variance")
log(f"  K-Means: Best K={best_k_sil} (Silhouette={max(silhouette_scores_km):.4f})")
log(f"  GMM: Best K={best_k_gmm_bic} (by BIC)")
log(f"\n  Key insight: Clusters align with income/location segments,")
log(f"  confirming that housing prices are driven by socioeconomic geography.")
log(f"\n  Next step: 05_streamlit_app.py")

report_path = f'{REPORT_DIR}/04_Unsupervised_Report.txt'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
log(f"\n  Report saved: {report_path}")
