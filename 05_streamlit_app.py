"""
==============================================================================
 STEP 05 — STREAMLIT WEB APPLICATION
 Housing Price Estimation | AIT511 ML Project-II
==============================================================================
 Run: streamlit run 05_streamlit_app.py
==============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Housing Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────────────────────
# Load models and data
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    scaler = joblib.load('models/scaler.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    best_model = joblib.load('models/best_model.pkl')
    all_models = {}
    model_files = {
        'Linear Regression': 'Linear_Regression.pkl',
        'Polynomial Reg (deg=2)': 'Polynomial_Reg_deg=2.pkl',
        'Ridge Regression': 'Ridge_Regression.pkl',
        'Lasso Regression': 'Lasso_Regression.pkl',
        'Bayesian Ridge': 'Bayesian_Ridge.pkl',
        'Decision Tree': 'Decision_Tree.pkl',
        'Bagging Regressor': 'Bagging_Regressor.pkl',
        'Random Forest': 'Random_Forest.pkl',
        'Gradient Boosting': 'Gradient_Boosting.pkl',
    }
    for name, fname in model_files.items():
        path = f'models/{fname}'
        if os.path.exists(path):
            all_models[name] = joblib.load(path)
    return scaler, feature_cols, best_model, all_models

@st.cache_data
def load_data():
    df = pd.read_csv('california_housing.csv')
    comparison = None
    comp_path = 'reports/model_comparison.csv'
    if os.path.exists(comp_path):
        comparison = pd.read_csv(comp_path)
    return df, comparison

scaler, feature_cols, best_model, all_models = load_models()
df, comparison_df = load_data()

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Price Predictor",
    "📊 Model Comparison",
    "🗺️ Data Explorer",
    "📈 EDA Plots"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**AIT511 ML Project-II**")
st.sidebar.markdown("Housing Price Estimation")
st.sidebar.markdown("California Housing Dataset")

# ──────────────────────────────────────────────────────────────────────────────
# Helper: preprocess input
# ──────────────────────────────────────────────────────────────────────────────
def preprocess_input(medinc, houseage, averms, avebed, pop, aveocc, lat, lon):
    bedroom_ratio = avebed / max(averms, 0.01)
    rooms_per_person = averms / max(aveocc, 0.01)
    pop_per_household = pop / max(aveocc, 0.01)
    income_per_room = medinc / max(averms, 0.01)
    log_averms = np.log1p(min(averms, 20))
    log_avebed = np.log1p(min(avebed, 5))
    log_pop = np.log1p(min(pop, 10000))
    log_aveocc = np.log1p(min(aveocc, 10))

    features = pd.DataFrame([{
        'MedInc': medinc,
        'HouseAge': houseage,
        'Latitude': lat,
        'Longitude': lon,
        'BedroomRatio': bedroom_ratio,
        'RoomsPerPerson': rooms_per_person,
        'PopPerHousehold': min(pop_per_household, 5000),
        'IncomePerRoom': income_per_room,
        'Log_AveRooms': log_averms,
        'Log_AveBedrms': log_avebed,
        'Log_Population': log_pop,
        'Log_AveOccup': log_aveocc,
    }])
    return features[feature_cols]

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: PRICE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Price Predictor":
    st.title("🏠 California Housing Price Estimator")
    st.markdown("Enter property details below to get an estimated housing price.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Property Details")
        medinc = st.slider("Median Income ($10K)", 0.5, 15.0, 3.5, 0.1,
                           help="Median income in block group (in tens of thousands)")
        houseage = st.slider("House Age (years)", 1, 52, 29, 1,
                             help="Median house age in block group")
        averms = st.slider("Average Rooms", 1.0, 15.0, 5.2, 0.1,
                           help="Average rooms per household")
        avebed = st.slider("Average Bedrooms", 0.5, 5.0, 1.1, 0.1,
                           help="Average bedrooms per household")

    with col2:
        st.subheader("Location & Population")
        pop = st.slider("Population", 3, 10000, 1200, 50,
                        help="Block group population")
        aveocc = st.slider("Average Occupancy", 1.0, 8.0, 2.8, 0.1,
                           help="Average household members")
        lat = st.slider("Latitude", 32.5, 42.0, 35.6, 0.1,
                        help="Block group latitude")
        lon = st.slider("Longitude", -124.4, -114.3, -119.6, 0.1,
                        help="Block group longitude")

    st.markdown("---")

    model_choice = st.selectbox(
        "Select Model",
        ["Gradient Boosting (Best)"] + list(all_models.keys())
    )

    if st.button("🔮 Predict Price", type="primary", use_container_width=True):
        features = preprocess_input(medinc, houseage, averms, avebed, pop, aveocc, lat, lon)

        if model_choice == "Gradient Boosting (Best)":
            model_to_use = best_model
            use_scaled = False
        else:
            model_to_use = all_models[model_choice]
            linear_models = ['Linear Regression', 'Ridge Regression', 'Lasso Regression',
                           'Bayesian Ridge', 'Polynomial Reg (deg=2)']
            use_scaled = model_choice in linear_models

        if use_scaled:
            features_input = pd.DataFrame(scaler.transform(features), columns=feature_cols)
        else:
            features_input = features

        prediction = model_to_use.predict(features_input)[0]
        price_dollars = prediction * 100000

        st.markdown("---")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Estimated Price", f"${price_dollars:,.0f}")
        with col_b:
            st.metric("Raw Prediction", f"{prediction:.4f} ($100K units)")
        with col_c:
            percentile = (df['MedHouseVal'] < prediction).mean() * 100
            st.metric("Price Percentile", f"{percentile:.0f}th")

        if prediction >= 4.9:
            st.warning("⚠️ Prediction near the dataset ceiling ($500K). Actual price may be higher.")

        st.markdown("### How this compares")
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.hist(df['MedHouseVal'] * 100000, bins=60, color='steelblue', alpha=0.7, edgecolor='white')
        ax.axvline(x=price_dollars, color='red', linewidth=3, linestyle='--', label=f'Your Estimate: ${price_dollars:,.0f}')
        ax.set_xlabel('House Price ($)')
        ax.set_ylabel('Count')
        ax.legend(fontsize=10)
        ax.set_title('Predicted Price vs California Distribution')
        st.pyplot(fig)
        plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Comparison":
    st.title("📊 Model Performance Comparison")
    st.markdown("Comparison of all 10 regression models trained on California Housing data.")
    st.markdown("---")

    if comparison_df is not None:
        st.subheader("Test Set Performance")
        styled = comparison_df.sort_values('R2_Test', ascending=False).reset_index(drop=True)
        styled.index = styled.index + 1
        st.dataframe(styled, use_container_width=True, height=400)

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("R² Score (Test)")
            fig, ax = plt.subplots(figsize=(8, 5))
            names = [m.split('. ', 1)[1] if '. ' in m else m for m in styled['Model']]
            colors = ['#2ecc71' if r2 > 0.8 else '#f39c12' if r2 > 0.7 else '#e74c3c'
                     for r2 in styled['R2_Test']]
            ax.barh(range(len(names)), styled['R2_Test'], color=colors, edgecolor='white')
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=9)
            ax.set_xlabel('R² Score')
            ax.set_title('Model R² Comparison')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("MAE (Test)")
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#2ecc71' if mae < 0.35 else '#f39c12' if mae < 0.45 else '#e74c3c'
                     for mae in styled['MAE_Test']]
            ax.barh(range(len(names)), styled['MAE_Test'], color=colors, edgecolor='white')
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels(names, fontsize=9)
            ax.set_xlabel('MAE ($100K)')
            ax.set_title('Model MAE Comparison')
            ax.grid(axis='x', alpha=0.3)
            st.pyplot(fig)
            plt.close()

        st.markdown("---")
        st.subheader("Overfitting Analysis (Train vs Test R²)")
        fig, ax = plt.subplots(figsize=(10, 5))
        x_pos = range(len(names))
        ax.bar([p - 0.2 for p in x_pos], styled['R2_Train'], width=0.4,
               label='Train R²', color='#3498db', alpha=0.8)
        ax.bar([p + 0.2 for p in x_pos], styled['R2_Test'], width=0.4,
               label='Test R²', color='#e74c3c', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('R² Score')
        ax.set_title('Train vs Test R² — Overfitting Check')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.warning("Run 03_Model_Training_and_Comparison.py first to generate comparison data.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Data Explorer":
    st.title("🗺️ California Housing Data Explorer")
    st.markdown("---")

    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Records", f"{len(df):,}")
    col2.metric("Features", f"{df.shape[1]-1}")
    col3.metric("Mean Price", f"${df['MedHouseVal'].mean()*100000:,.0f}")
    col4.metric("Median Price", f"${df['MedHouseVal'].median()*100000:,.0f}")

    st.markdown("---")
    st.subheader("Geographic Distribution")

    price_col = st.selectbox("Color by:", ['MedHouseVal', 'MedInc', 'HouseAge', 'AveRooms'])
    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(df['Longitude'], df['Latitude'],
                        c=df[price_col], cmap='RdYlGn',
                        alpha=0.4, s=5)
    plt.colorbar(scatter, ax=ax, label=price_col)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_title(f'California Map — Colored by {price_col}')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Feature Statistics")
    st.dataframe(df.describe().T.round(3), use_container_width=True)

    st.markdown("---")
    st.subheader("Sample Data")
    st.dataframe(df.head(50), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: EDA PLOTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 EDA Plots":
    st.title("📈 Exploratory Data Analysis Plots")
    st.markdown("All plots generated during the analysis pipeline.")
    st.markdown("---")

    plots_dir = 'plots'
    plot_files = sorted([f for f in os.listdir(plots_dir) if f.endswith('.png')])

    if not plot_files:
        st.warning("No plots found. Run the analysis scripts first.")
    else:
        for pf in plot_files:
            name = pf.replace('.png', '').replace('_', ' ').lstrip('0123456789 ')
            st.subheader(name.title())
            st.image(f'plots/{pf}', use_container_width=True)
            st.markdown("---")

# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit + scikit-learn")
st.sidebar.markdown("Dataset: California Housing (StatLib)")
