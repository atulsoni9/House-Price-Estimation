"""
Generate a Word (.docx) report for ML Project-II: Housing Price Estimation.
"""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
import os

PLOTS = 'plots'
OUT = 'reports/ML_Project2_Report.docx'

doc = Document()

# ── Styles ───────────────────────────────────────────────────────────────────
style = doc.styles['Normal']
font = style.font
font.name = 'Calibri'
font.size = Pt(11)
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.space_before = Pt(2)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(41, 128, 185)
    return h

def add_para(text, bold=False, italic=False, size=11, color=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    return p

def add_bullet(text):
    p = doc.add_paragraph(text, style='List Bullet')
    return p

def add_image(fname, caption=None, width=Inches(6.2)):
    path = f'{PLOTS}/{fname}'
    if os.path.exists(path):
        doc.add_picture(path, width=width)
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            p = doc.add_paragraph()
            run = p.add_run(caption)
            run.italic = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor(127, 140, 141)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_table(headers, rows, highlight_first=False):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Light Shading Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
                    if highlight_first and r_idx == 0:
                        run.bold = True
                        run.font.color.rgb = RGBColor(39, 174, 96)
    return table


# ══════════════════════════════════════════════════════════════════════════════
# COVER PAGE
# ══════════════════════════════════════════════════════════════════════════════
for _ in range(6):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('Housing Price Estimation\nUsing Machine Learning')
run.bold = True
run.font.size = Pt(28)
run.font.color.rgb = RGBColor(41, 128, 185)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('AIT511 — Machine Learning\nCourse Project-II')
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(100, 100, 100)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('Problem 4.2: Housing Price Estimation (Regression)\nDataset: California Housing | 20,640 Records | 8 Features')
run.font.size = Pt(12)
run.font.color.rgb = RGBColor(149, 165, 166)

doc.add_paragraph()
doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('Best Model: Gradient Boosting\nR² = 0.84  |  MAE = $30,258')
run.bold = True
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(39, 174, 96)

doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('December 2026')
run.font.size = Pt(12)
run.font.color.rgb = RGBColor(127, 140, 141)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION & DATASET
# ══════════════════════════════════════════════════════════════════════════════
add_heading('1. Introduction & Dataset', level=1)

add_para('Goal: Predict the median house value for California districts based on census data '
         '(income, house age, rooms, population, and location).', bold=True, size=11)

add_para('Pipeline: EDA → Preprocessing → 10 Supervised Models → Unsupervised (PCA + Clustering) → Streamlit App',
         italic=True, size=10, color=(127, 140, 141))

add_heading('Dataset: California Housing', level=2)

add_table(
    ['Property', 'Value'],
    [
        ['Source', 'StatLib repository (1990 California Census)'],
        ['Total Records', '20,640 census block groups'],
        ['Input Features', '8 (all numeric/continuous)'],
        ['Target Variable', 'MedHouseVal (Median House Value in $100K)'],
        ['Missing Values', '0 (completely clean)'],
        ['Duplicate Rows', '0'],
    ]
)

doc.add_paragraph()
add_heading('Features', level=3)

add_table(
    ['Feature', 'Description', 'Mean', 'Std'],
    [
        ['MedInc', 'Median income ($10K units)', '3.87', '1.90'],
        ['HouseAge', 'Median house age (years)', '28.64', '12.59'],
        ['AveRooms', 'Avg rooms per household', '5.43', '2.47'],
        ['AveBedrms', 'Avg bedrooms per household', '1.10', '0.47'],
        ['Population', 'Block group population', '1425', '1132'],
        ['AveOccup', 'Avg household occupancy', '3.07', '10.39'],
        ['Latitude', 'Geographic latitude', '35.63', '2.14'],
        ['Longitude', 'Geographic longitude', '-119.57', '2.00'],
    ]
)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 2. EDA
# ══════════════════════════════════════════════════════════════════════════════
add_heading('2. Exploratory Data Analysis (EDA)', level=1)

add_heading('Finding 1: Income is the #1 Predictor', level=2)
add_bullet('MedInc has the strongest correlation with price (r = 0.69, explains ~47% of variance)')
add_bullet('Higher income → consistently higher house prices (monotonic relationship)')

add_heading('Finding 2: Location Matters Hugely', level=2)
add_bullet('Coastal California (SF Bay, LA, San Diego) = 2–3x more expensive than inland')
add_bullet('Latitude & Longitude encode spatial price variation non-linearly')

add_heading('Finding 3: Data Quality Issues', level=2)
add_bullet('Target CAPPED at $500,001 — 965 records (4.7%) have this ceiling')
add_bullet('Extreme outliers: AveOccup max=1,243 people/household, AveRooms max=142')
add_bullet('4 features highly right-skewed (AveOccup skew=97.6!) → need log-transform')

add_heading('Finding 4: Multicollinearity', level=2)
add_bullet('AveRooms ↔ AveBedrms: r=0.85, VIF>6 — Solution: ratio features + regularization')

add_heading('EDA Visualizations', level=2)
add_image('01_target_distribution.png', 'Figure 1: Target distribution — right-skewed, capped at $500K')
add_image('04_correlation_matrix.png', 'Figure 2: Correlation heatmap — MedInc (0.69) is the strongest predictor')
add_image('06_geographic_analysis.png', 'Figure 3: Geographic analysis — coastal areas are 2-3x more expensive')
add_image('08_income_analysis.png', 'Figure 4: House prices by income bracket — clear monotonic trend')

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
add_heading('3. Data Preprocessing & Feature Engineering', level=1)

add_heading('A. Outlier Clipping', level=2)
add_para('Capped extreme values (no rows removed):', bold=True)
add_bullet('AveRooms → max 20 (was 142), 69 values affected')
add_bullet('AveBedrms → max 5 (was 34), 45 values affected')
add_bullet('AveOccup → max 10 (was 1,243), 37 values affected')
add_bullet('Population → max 10,000 (was 35,682), 23 values affected')

add_heading('B. Feature Engineering (4 New Features)', level=2)
add_table(
    ['Feature', 'Formula', 'Purpose'],
    [
        ['BedroomRatio', 'AveBedrms / AveRooms', 'What fraction are bedrooms?'],
        ['RoomsPerPerson', 'AveRooms / AveOccup', 'How spacious is the housing?'],
        ['PopPerHousehold', 'Population / AveOccup', 'Household count estimate'],
        ['IncomePerRoom', 'MedInc / AveRooms', 'Affordability measure'],
    ]
)

add_heading('C. Log-Transform Skewed Features', level=2)
add_para('Applied log(1+x) to 4 highly skewed features:')
add_table(
    ['Feature', 'Skew Before', 'Skew After', 'Improvement'],
    [
        ['AveOccup', '97.6', '0.63', 'Near-symmetric ✔'],
        ['AveBedrms', '31.3', '6.5', 'Much better ✔'],
        ['AveRooms', '20.7', '0.6', 'Near-symmetric ✔'],
        ['Population', '4.9', '-1.1', 'Much better ✔'],
    ]
)

add_heading('D. Train/Test Split & Scaling', level=2)
add_bullet('Train: 16,512 records (80%) | Test: 4,128 records (20%)')
add_bullet('StandardScaler applied (mean=0, std=1) for linear models')
add_bullet('Final feature set: 12 features')

add_heading('Preprocessing Visualizations', level=2)
add_image('10_log_transform_comparison.png', 'Figure 5: Log-transform dramatically reduces skewness')
add_image('05_feature_vs_target.png', 'Figure 6: All 8 features vs target — MedInc shows clearest trend')
add_image('03_boxplots.png', 'Figure 7: Box plots showing outlier ranges for all features')
add_image('11_final_feature_correlations.png', 'Figure 8: Final 12-feature correlations with target')

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════
add_heading('4. Model Training & Comparison', level=1)

add_para('We trained 10 regression models — from simple linear to advanced ensemble methods:', bold=True)

add_heading('Performance Table (sorted by Test R²)', level=2)
add_table(
    ['#', 'Model', 'Type', 'Test R²', 'MAE', 'Error ($)', 'Train R²'],
    [
        ['10', 'Gradient Boosting', 'Ensemble', '0.8401', '0.3026', '$30,258', '0.9209'],
        ['9', 'Random Forest', 'Ensemble', '0.8035', '0.3324', '$33,240', '0.9336'],
        ['8', 'Bagging Regressor', 'Ensemble', '0.7753', '0.3684', '$36,840', '0.8714'],
        ['3', 'Polynomial (deg=2)', 'Non-linear', '0.7201', '0.4240', '$42,400', '0.7425'],
        ['7', 'Decision Tree', 'Tree', '0.6967', '0.4235', '$42,350', '0.8162'],
        ['1', 'OLS (statsmodels)', 'Linear', '0.6572', '0.4869', '$48,690', '0.6730'],
        ['2', 'Linear Regression', 'Linear', '0.6572', '0.4869', '$48,690', '0.6730'],
        ['4', 'Ridge (L2)', 'Regularized', '0.6572', '0.4869', '$48,690', '0.6730'],
        ['6', 'Bayesian Ridge', 'Probabilistic', '0.6572', '0.4869', '$48,690', '0.6730'],
        ['5', 'Lasso (L1)', 'Regularized', '0.6571', '0.4869', '$48,690', '0.6728'],
    ],
    highlight_first=True
)

doc.add_paragraph()
add_para('★ BEST MODEL: Gradient Boosting — R² = 0.84, Avg Error = $30,258, 5-Fold CV R² = 0.835 (±0.004)',
         bold=True, size=12, color=(39, 174, 96))

add_heading('Understanding the Metrics', level=2)
add_bullet('R² (R-squared): How much of the price variation the model explains. 0.84 = 84%. 1.0 = perfect.')
add_bullet('MAE: Average prediction error in $100K units. 0.30 ≈ $30,000 average error.')
add_bullet('Cross-validation (5-fold): GB=0.835, RF=0.803, Bagging=0.777 — all stable across folds.')

add_heading('Key Observations', level=2)
add_bullet('Ensemble methods (GB, RF, Bagging) massively outperform linear models (~0.66 → ~0.84)')
add_bullet('All linear models perform similarly (~R²=0.66) — data has strong non-linearities')
add_bullet('Top features by importance: IncomePerRoom (0.34), MedInc (0.20), RoomsPerPerson (0.13)')

add_heading('Model Visualizations', level=2)
add_image('12_model_comparison.png', 'Figure 9: Model comparison — MAE, RMSE, R² side by side')
add_image('15_feature_importance.png', 'Figure 10: Gradient Boosting feature importance')
add_image('13_actual_vs_predicted.png', 'Figure 11: Actual vs Predicted for top 4 models')
add_image('14_residual_plots.png', 'Figure 12: Residual analysis for top 4 models')

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 5. UNSUPERVISED
# ══════════════════════════════════════════════════════════════════════════════
add_heading('5. Unsupervised Learning', level=1)

add_heading('PCA (Principal Component Analysis)', level=2)
add_bullet('6 components capture 91.8% of all variance (out of 12 features). 7 = 95%.')
add_bullet('PC1 is dominated by room size/spaciousness. PC2 by income/affordability.')
add_bullet('SVD (Truncated Singular Value Decomposition) gives identical results on centered data.')

add_heading('K-Means Clustering (Best K=5)', level=2)
add_para('Optimal K=5 by Silhouette Score (0.21):')
add_table(
    ['Cluster', 'Size', 'Description', 'Avg Price'],
    [
        ['0', '5,213', 'Low income, urban LA', '$162K'],
        ['1', '5,201', 'Moderate, Northern CA', '$175K'],
        ['2', '224', 'Rural outliers', '$154K'],
        ['3', '3,925', 'High income, coastal', '$311K'],
        ['4', '1,949', 'Young housing, Central CA', '$210K'],
    ]
)

add_heading('GMM (Gaussian Mixture Model)', level=2)
add_bullet('Best K=10 (by BIC criterion) — finer-grained subgroups')
add_bullet('Price range: $115K (inland, low income) to $287K (coastal, high income)')

doc.add_paragraph()
add_para('Key Insight: Clusters confirm that housing prices are driven by Income + Location.',
         bold=True, size=11, color=(41, 128, 185))

add_heading('Unsupervised Visualizations', level=2)
add_image('17_pca_analysis.png', 'Figure 13: PCA scree plot and 2D projection colored by price')
add_image('19_clustering_metrics.png', 'Figure 14: Elbow method, Silhouette scores, and BIC/AIC')
add_image('20_cluster_scatter.png', 'Figure 15: K-Means and GMM clusters in PCA space')
add_image('21_cluster_price_dist.png', 'Figure 16: Price distribution by cluster')

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════════
# 6. STREAMLIT
# ══════════════════════════════════════════════════════════════════════════════
add_heading('6. Streamlit Web Application', level=1)

add_para('Run command:  python -m streamlit run 05_streamlit_app.py', bold=True, size=11, color=(142, 68, 173))

add_heading('App Features (4 Pages)', level=2)

add_para('▶ Price Predictor', bold=True)
add_para('Enter property details using 8 sliders and get an instant price estimate. '
         'Choose any of the 10 trained models. Shows price percentile and comparison histogram.')

add_para('▶ Model Comparison', bold=True)
add_para('Side-by-side R², MAE charts for all 10 models. Overfitting analysis (Train vs Test R²).')

add_para('▶ Data Explorer', bold=True)
add_para('Interactive California geographic map colored by price/income. '
         'Full dataset statistics and raw data viewer.')

add_para('▶ EDA Plots', bold=True)
add_para('Gallery of all 21 generated visualizations from the analysis pipeline.')

# ══════════════════════════════════════════════════════════════════════════════
# 7. CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════════
add_heading('7. Conclusions', level=1)

add_heading('Top 5 Findings', level=2)
add_bullet('1. Median Income is the #1 predictor of house prices (r=0.69)')
add_bullet('2. Location (coastal vs inland) is the #2 factor — 2-3x price difference')
add_bullet('3. Gradient Boosting is the best model (R²=0.84, MAE=$30K, CV stable)')
add_bullet('4. Engineered features (IncomePerRoom, RoomsPerPerson) significantly boost tree models')
add_bullet('5. 5 natural housing clusters align with income/geography (K-Means + GMM)')

add_heading('Limitations', level=2)
add_bullet('Target capped at $500K — model cannot predict above this ceiling')
add_bullet('1990 census data — may not reflect current market dynamics')
add_bullet('Block-group aggregation loses individual property details')
add_bullet('No categorical features (property type, school ratings, crime data)')

add_heading('Future Improvements', level=2)
add_bullet('Try XGBoost / LightGBM for potentially better performance')
add_bullet('Hyperparameter tuning with GridSearchCV / Optuna')
add_bullet('Add external features: school ratings, crime data, coast proximity')
add_bullet('Stacking ensemble (combine linear + tree models)')
add_bullet('Deploy Streamlit app to cloud (Streamlit Cloud / Heroku)')

# ══════════════════════════════════════════════════════════════════════════════
# 8. DELIVERABLES
# ══════════════════════════════════════════════════════════════════════════════
add_heading('8. Project Deliverables', level=1)
add_bullet('7 Python scripts (EDA, Preprocessing, Models, Unsupervised, Streamlit, Report, PDF)')
add_bullet('21 visualization plots across all analysis stages')
add_bullet('10 trained model files (.pkl) + scaler + feature list')
add_bullet('5 step-by-step reports + 1 final consolidated report')
add_bullet('Interactive Streamlit web application (4 pages)')
add_bullet('requirements.txt and README.md')

# ══════════════════════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════════════════════
os.makedirs('reports', exist_ok=True)
doc.save(OUT)
print(f"Word report generated: {OUT}")
print("Done!")
