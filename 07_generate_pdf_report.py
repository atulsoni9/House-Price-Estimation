"""
Generate concise PDF report — no duplicate/overlapping plots, 2x2 grids readable.
Selected 15 unique plots (removed overlapping content).
"""

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import os

PLOTS = 'plots'
OUT = 'reports/ML_Project2_Report_v2.pdf'

def txt(fig, x, y, text, sz=9, color='#2c3e50', weight='normal', ha='left'):
    fig.text(x, y, text, fontsize=sz, color=color, fontweight=weight,
             ha=ha, fontfamily='sans-serif')

def heading(fig, y, title):
    fig.text(0.07, y, title, fontsize=13, fontweight='bold', color='#2980b9')
    fig.text(0.07, y - 0.007, '\u2500' * 72, fontsize=6, color='#bdc3c7')
    return y - 0.022

def sub(fig, y, title):
    fig.text(0.07, y, title, fontsize=10.5, fontweight='bold', color='#34495e')
    return y - 0.018

def bul(fig, y, text, x=0.09):
    fig.text(x - 0.012, y + 0.001, '\u2022', fontsize=8, color='#27ae60')
    fig.text(x, y, text, fontsize=8.5, color='#34495e')
    return y - 0.017

def add_img(ax, path):
    if os.path.exists(path):
        ax.imshow(mpimg.imread(path))
    ax.axis('off')

def plot_2x2(fig, imgs, top, bot):
    """4 plots in a 2x2 grid — each gets decent space."""
    n = len(imgs)
    cols = 2
    rows = (n + 1) // 2
    gs = gridspec.GridSpec(rows, cols, figure=fig, left=0.04, right=0.96,
                           bottom=bot, top=top, wspace=0.06, hspace=0.10)
    for i, (fname, cap) in enumerate(imgs):
        ax = fig.add_subplot(gs[i])
        add_img(ax, f'{PLOTS}/{fname}')
        ax.set_title(cap, fontsize=7.5, color='#444444', pad=3)

def plot_2x1(fig, imgs, top, bot):
    """2 plots side by side."""
    gs = gridspec.GridSpec(1, len(imgs), figure=fig, left=0.04, right=0.96,
                           bottom=bot, top=top, wspace=0.06)
    for i, (fname, cap) in enumerate(imgs):
        ax = fig.add_subplot(gs[i])
        add_img(ax, f'{PLOTS}/{fname}')
        ax.set_title(cap, fontsize=7.5, color='#444444', pad=3)

def plot_1(fig, fname, cap, top, bot, left=0.15, right=0.85):
    """1 plot centered."""
    gs = gridspec.GridSpec(1, 1, figure=fig, left=left, right=right,
                           bottom=bot, top=top)
    ax = fig.add_subplot(gs[0])
    add_img(ax, f'{PLOTS}/{fname}')
    ax.set_title(cap, fontsize=8, color='#444444', pad=3)


# ══════════════════════════════════════════════════════════════════════════════
with PdfPages(OUT) as pdf:

    # ── PAGE 1: COVER ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('#2c3e50')
    txt(fig, 0.5, 0.75, 'Housing Price Estimation', 32, 'white', 'bold', 'center')
    txt(fig, 0.5, 0.69, 'Using Machine Learning', 22, '#ecf0f1', ha='center')
    txt(fig, 0.5, 0.63, '\u2500' * 40, 14, '#3498db', ha='center')
    txt(fig, 0.5, 0.56, 'AIT511 \u2014 Machine Learning  |  Course Project-II', 15, '#bdc3c7', ha='center')
    txt(fig, 0.5, 0.50, 'Problem 4.2: Housing Price Estimation (Regression)', 13, '#95a5a6', ha='center')
    txt(fig, 0.5, 0.46, 'Dataset: California Housing  |  20,640 Records  |  8 Features', 13, '#95a5a6', ha='center')
    fig.patches.append(plt.Rectangle((0.15, 0.30), 0.70, 0.08,
                       transform=fig.transFigure, facecolor='#27ae60', alpha=0.9, linewidth=0))
    txt(fig, 0.5, 0.345, 'Best Model: Gradient Boosting', 16, 'white', 'bold', 'center')
    txt(fig, 0.5, 0.315, 'R\u00b2 = 0.84   |   MAE = $30,258   |   10 Models Compared', 13, '#d5f5e3', ha='center')
    txt(fig, 0.5, 0.20, 'Tools: Python, scikit-learn, statsmodels, Streamlit, matplotlib', 11, '#7f8c8d', ha='center')
    txt(fig, 0.5, 0.08, 'December 2026', 12, '#7f8c8d', ha='center')
    pdf.savefig(fig); plt.close()

    # ── PAGE 2: INTRO + DATASET + EDA TEXT ───────────────────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    y = 0.96

    y = heading(fig, y, '1. Introduction & Dataset')
    txt(fig, 0.07, y, 'Goal:', 9, weight='bold')
    txt(fig, 0.14, y, 'Predict median house value for California districts from census data.', 8.5, '#34495e')
    y -= 0.018
    txt(fig, 0.07, y, 'Pipeline:', 9, weight='bold')
    txt(fig, 0.17, y, 'EDA  \u2192  Preprocessing  \u2192  10 Supervised Models  \u2192  Unsupervised (PCA + Clustering)  \u2192  Streamlit App', 8.5, '#7f8c8d')
    y -= 0.022

    y = sub(fig, y, 'Dataset: California Housing (StatLib / scikit-learn)')
    txt(fig, 0.09, y, 'Records: 20,640  |  Features: 8 numeric  |  Target: MedHouseVal ($100K)  |  Missing: 0  |  Duplicates: 0', 8.5, '#34495e')
    y -= 0.020
    feats = [
        ('MedInc', 'Median income ($10K)', 'Population', 'Block group pop.', 'Latitude', 'Lat coordinate'),
        ('HouseAge', 'Median house age (yrs)', 'AveOccup', 'Avg household size', 'Longitude', 'Long coordinate'),
        ('AveRooms', 'Avg rooms/household', 'AveBedrms', 'Avg bedrooms/household', '', ''),
    ]
    for row in feats:
        for i in range(0, 6, 2):
            if row[i]:
                cx = 0.09 + (i // 2) * 0.31
                txt(fig, cx, y, row[i], 8.5, '#2980b9', 'bold')
                txt(fig, cx + 0.10, y, row[i+1], 8.5, '#34495e')
        y -= 0.016
    y -= 0.012

    y = heading(fig, y, '2. Exploratory Data Analysis \u2014 Key Findings')

    y = sub(fig, y, 'Finding 1: Income is the #1 Predictor')
    y = bul(fig, y, 'MedInc has strongest correlation with price (r = 0.69, explains ~47% of variance)')
    y = bul(fig, y, 'Higher income \u2192 consistently higher house prices (monotonic relationship)')
    y -= 0.005

    y = sub(fig, y, 'Finding 2: Location Matters Hugely')
    y = bul(fig, y, 'Coastal California (SF Bay, LA, San Diego) = 2\u20133x more expensive than inland')
    y -= 0.005

    y = sub(fig, y, 'Finding 3: Data Quality Issues')
    y = bul(fig, y, 'Target CAPPED at $500,001 \u2014 965 records (4.7%) have this ceiling')
    y = bul(fig, y, 'Extreme outliers: AveOccup max=1,243, AveRooms max=142 \u2014 4 features highly skewed')
    y -= 0.005

    y = sub(fig, y, 'Finding 4: Multicollinearity')
    y = bul(fig, y, 'AveRooms \u2194 AveBedrms: r=0.85, VIF>6 \u2014 Solution: ratio features + regularization')
    y -= 0.008

    # 4 EDA plots in 2x2 — each ~25% of remaining page
    # Kept: 01 (target dist), 04 (corr heatmap), 06 (geo map), 08 (income bars)
    # Dropped: 02 (feature dist — overlaps with 03 boxplots)
    #          03 (boxplots — outlier info already in text)
    #          05 (feature vs target — overlaps with 09)
    #          07 (pairplot — redundant with correlation)
    #          09 (engineered scatter — overlaps with 05)
    #          11 (corr bar — overlaps with 04 heatmap)
    plot_2x2(fig, [
        ('01_target_distribution.png', 'Target Distribution (capped at $500K)'),
        ('04_correlation_matrix.png', 'Correlation Heatmap (MedInc=0.69)'),
        ('06_geographic_analysis.png', 'Geographic Price & Income Map'),
        ('08_income_analysis.png', 'Price by Income Bracket'),
    ], top=y - 0.005, bot=0.03)

    pdf.savefig(fig); plt.close()

    # ── PAGE 3: PREPROCESSING + PLOTS ────────────────────────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    y = 0.96

    y = heading(fig, y, '3. Data Preprocessing & Feature Engineering')

    y = sub(fig, y, 'A. Outlier Clipping (cap extreme values, keep all rows)')
    y = bul(fig, y, 'AveRooms \u2192 max 20 (69 affected)  |  AveBedrms \u2192 max 5 (45)  |  AveOccup \u2192 max 10 (37)  |  Pop \u2192 max 10K (23)')
    y -= 0.005

    y = sub(fig, y, 'B. Feature Engineering (4 New Ratio Features)')
    y = bul(fig, y, 'BedroomRatio = Bedrms/Rooms  |  RoomsPerPerson = Rooms/Occup  |  PopPerHousehold  |  IncomePerRoom')
    y -= 0.005

    y = sub(fig, y, 'C. Log-Transform (reduces skewness dramatically)')
    y = bul(fig, y, 'AveOccup: 97.6\u21920.6  |  AveRooms: 20.7\u21920.6  |  AveBedrms: 31.3\u21926.5  |  Population: 4.9\u2192-1.1')
    y -= 0.005

    y = sub(fig, y, 'D. Train/Test Split & Scaling')
    y = bul(fig, y, 'Train: 16,512 (80%)  |  Test: 4,128 (20%)  |  StandardScaler  |  Final: 12 features')
    y -= 0.008

    # Each multi-panel plot gets FULL WIDTH on its own row — stacked vertically
    # Row 1: Log-transform (2x4 = 8 subplots inside)
    plot_1(fig, '10_log_transform_comparison.png',
           'Before vs After Log-Transform',
           top=0.58, bot=0.32, left=0.04, right=0.96)

    # Row 2: Boxplots (2x4 = 8 subplots inside)
    plot_1(fig, '03_boxplots.png',
           'Box Plots \u2014 Outlier Detection',
           top=0.29, bot=0.04, left=0.04, right=0.96)

    pdf.savefig(fig); plt.close()

    # ── PAGE 3b: MORE PREPROCESSING PLOTS (stacked, full width each) ────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    txt(fig, 0.5, 0.97, 'Preprocessing Visualizations (continued)', 13, '#2980b9', 'bold', 'center')

    # Row 1: Feature vs Target (2x4 = 8 subplots)
    plot_1(fig, '05_feature_vs_target.png',
           'All 8 Features vs Target (with Pearson r values)',
           top=0.93, bot=0.55, left=0.04, right=0.96)

    # Row 2: Final feature correlations (single bar chart — simpler, centered)
    plot_1(fig, '11_final_feature_correlations.png',
           'Final 12-Feature Correlations with Target',
           top=0.52, bot=0.14, left=0.10, right=0.90)

    pdf.savefig(fig); plt.close()

    # ── PAGE 4: MODEL TRAINING TABLE + PLOTS ────────────────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    y = 0.96

    y = heading(fig, y, '4. Model Training & Comparison (10 Models)')

    headers = ['#', 'Model', 'Type', 'Test R\u00b2', 'MAE', 'Error ($)', 'Train R\u00b2']
    col_x = [0.07, 0.10, 0.42, 0.57, 0.67, 0.77, 0.89]
    for i, h in enumerate(headers):
        txt(fig, col_x[i], y, h, 8.5, '#2c3e50', 'bold')
    y -= 0.004
    txt(fig, 0.07, y, '\u2500' * 80, 5, '#bdc3c7')
    y -= 0.013

    models_data = [
        ('10', 'Gradient Boosting', 'Ensemble', '0.8401', '0.3026', '$30,258', '0.9209', True),
        ('9', 'Random Forest', 'Ensemble', '0.8035', '0.3324', '$33,240', '0.9336', False),
        ('8', 'Bagging Regressor', 'Ensemble', '0.7753', '0.3684', '$36,840', '0.8714', False),
        ('3', 'Polynomial (deg=2)', 'Non-linear', '0.7201', '0.4240', '$42,400', '0.7425', False),
        ('7', 'Decision Tree', 'Tree', '0.6967', '0.4235', '$42,350', '0.8162', False),
        ('1', 'OLS (statsmodels)', 'Linear', '0.6572', '0.4869', '$48,690', '0.6730', False),
        ('2', 'Linear Regression', 'Linear', '0.6572', '0.4869', '$48,690', '0.6730', False),
        ('4', 'Ridge (L2)', 'Regularized', '0.6572', '0.4869', '$48,690', '0.6730', False),
        ('6', 'Bayesian Ridge', 'Probabilistic', '0.6572', '0.4869', '$48,690', '0.6730', False),
        ('5', 'Lasso (L1)', 'Regularized', '0.6571', '0.4869', '$48,690', '0.6728', False),
    ]
    for row in models_data:
        c = '#27ae60' if row[7] else '#34495e'
        w = 'bold' if row[7] else 'normal'
        for i, val in enumerate(row[:7]):
            txt(fig, col_x[i], y, val, 8.5, c, w)
        y -= 0.016

    y -= 0.005
    fig.patches.append(plt.Rectangle((0.06, y - 0.003), 0.88, 0.024,
                       transform=fig.transFigure, facecolor='#d5f5e3',
                       edgecolor='#27ae60', linewidth=1))
    txt(fig, 0.50, y + 0.004, '\u2605  BEST: Gradient Boosting  |  R\u00b2 = 0.84  |  Avg Error = $30,258  |  5-Fold CV R\u00b2 = 0.835',
        10, '#27ae60', 'bold', 'center')
    y -= 0.030

    y = sub(fig, y, 'Key Observations')
    y = bul(fig, y, 'R\u00b2 = % of price variation explained (0.84 = 84%).  MAE = avg error in $100K (0.30 \u2248 $30K).')
    y = bul(fig, y, 'Ensemble methods (GB, RF, Bagging) massively outperform linear models (~0.66 \u2192 ~0.84)')
    y = bul(fig, y, 'Top features: IncomePerRoom (0.34), MedInc (0.20), RoomsPerPerson (0.13), Longitude (0.10)')
    y -= 0.008

    # 2x2 model plots
    plot_2x2(fig, [
        ('12_model_comparison.png', 'Model Comparison (MAE, RMSE, R\u00b2)'),
        ('15_feature_importance.png', 'Feature Importance (Gradient Boosting)'),
        ('13_actual_vs_predicted.png', 'Actual vs Predicted (Top 4 Models)'),
        ('14_residual_plots.png', 'Residual Analysis (Top 4 Models)'),
    ], top=y - 0.005, bot=0.03)

    pdf.savefig(fig); plt.close()

    # ── PAGE 5: UNSUPERVISED + PLOTS ────────────────────────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    y = 0.96

    y = heading(fig, y, '5. Unsupervised Learning (PCA + Clustering)')

    y = sub(fig, y, 'PCA (Dimensionality Reduction)')
    y = bul(fig, y, '6 components capture 91.8% of variance (out of 12).  PC1=room size, PC2=income.  SVD=identical.')
    y -= 0.005

    y = sub(fig, y, 'K-Means Clustering (Best K=5, Silhouette=0.21)')
    y = bul(fig, y, 'Cl 0: 5,213, urban LA, $162K  |  Cl 1: 5,201, N. CA, $175K  |  Cl 2: 224, rural, $154K')
    y = bul(fig, y, 'Cl 3: 3,925, coastal high-income, $311K  |  Cl 4: 1,949, young housing, $210K')
    y -= 0.005

    y = sub(fig, y, 'GMM (Gaussian Mixture Model)')
    y = bul(fig, y, 'Best K=10 (by BIC). Finer clusters: $115K (inland) to $287K (coastal).')
    y -= 0.005

    fig.patches.append(plt.Rectangle((0.06, y - 0.003), 0.88, 0.020,
                       transform=fig.transFigure, facecolor='#ebf5fb',
                       edgecolor='#3498db', linewidth=1))
    txt(fig, 0.50, y + 0.002, 'Insight: Clusters confirm housing prices are driven by Income + Location',
        9.5, '#2980b9', 'bold', 'center')
    y -= 0.032

    # 2x2 unsupervised plots
    plot_2x2(fig, [
        ('17_pca_analysis.png', 'PCA Scree Plot & 2D Projection'),
        ('19_clustering_metrics.png', 'Elbow, Silhouette & BIC/AIC'),
        ('20_cluster_scatter.png', 'K-Means & GMM in PCA Space'),
        ('21_cluster_price_dist.png', 'Price Distribution by Cluster'),
    ], top=y - 0.005, bot=0.03)

    pdf.savefig(fig); plt.close()

    # ── PAGE 6: STREAMLIT + CONCLUSIONS + DELIVERABLES ───────────────────
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor('white')
    y = 0.96

    y = heading(fig, y, '6. Streamlit Web Application')
    y = bul(fig, y, 'Run:  python -m streamlit run 05_streamlit_app.py  \u2192  http://localhost:8501')
    y = bul(fig, y, '\u25b6 Price Predictor \u2014 8 sliders \u2192 instant price from any of 10 models + percentile + histogram')
    y = bul(fig, y, '\u25b6 Model Comparison \u2014 R\u00b2, MAE charts + overfitting analysis (Train vs Test)')
    y = bul(fig, y, '\u25b6 Data Explorer \u2014 Interactive California map, statistics, raw data')
    y = bul(fig, y, '\u25b6 EDA Plots \u2014 Gallery of all 21 visualizations')
    y -= 0.015

    y = heading(fig, y, '7. Conclusions')

    y = sub(fig, y, 'Top 5 Findings')
    findings = [
        '1. Median Income is the #1 predictor of house prices (r=0.69)',
        '2. Location (coastal vs inland) is the #2 factor \u2014 2-3x price difference',
        '3. Gradient Boosting is the best model (R\u00b2=0.84, MAE=$30K, 5-fold CV stable)',
        '4. Engineered features (IncomePerRoom, RoomsPerPerson) significantly boost tree models',
        '5. 5 natural housing clusters align with income/geography (K-Means + GMM)',
    ]
    for f in findings: y = bul(fig, y, f)
    y -= 0.008

    y = sub(fig, y, 'Limitations')
    y = bul(fig, y, 'Target capped at $500K  |  1990 census data  |  Block-group aggregation  |  No categorical features')
    y -= 0.008

    y = sub(fig, y, 'Future Improvements')
    y = bul(fig, y, 'XGBoost/LightGBM  |  Hyperparameter tuning (Optuna)  |  Stacking ensemble')
    y = bul(fig, y, 'External features (schools, crime)  |  Cloud deployment  |  Neural networks')
    y -= 0.015

    y = heading(fig, y, '8. Project Deliverables')
    deliverables = [
        '7 Python scripts (EDA, Preprocessing, Models, Unsupervised, Streamlit, Report, PDF)',
        '21 visualization plots across all analysis stages',
        '10 trained model files (.pkl) + scaler + feature list',
        '5 step reports + 1 final PDF report',
        'Interactive Streamlit web application (4 pages)',
        'requirements.txt + README.md',
    ]
    for d in deliverables: y = bul(fig, y, d)

    pdf.savefig(fig); plt.close()

print(f"PDF report generated: {OUT}")
print("6 pages — no duplicate plots, 2x2 grids clear, all content included!")
print()
print("Plots used (15 unique):")
print("  EDA:          01, 03, 04, 05, 06, 08, 11")
print("  Preprocess:   10")
print("  Models:       12, 13, 14, 15")
print("  Unsupervised: 17, 19, 20, 21")
print()
print("Plots dropped (6 — overlapping content):")
print("  02 (feature histograms — same info as 03 boxplots)")
print("  07 (pairplot — redundant with 04 correlation heatmap)")
print("  09 (engineered scatter — similar to 05 feature scatter)")
print("  16 (training time — minor, not needed)")
print("  18 (PCA loadings — similar to 17 PCA analysis)")
