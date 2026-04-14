"""
=============================================================================
 MEDICAL COST PREDICTION — Streamlit Deployment App
 Author  : Bijay Oak
 Run     : streamlit run app.py
 Requires: medical_cost_ml_pipeline.py to have been run first
           (generates saved_models/ directory)
=============================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Cost Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {background-color: #0f1923; color: #e0e6ef;}
    .stApp {background-color: #0f1923;}
    .metric-card {background:#162030; border:1px solid #1e3a5f; border-radius:12px; padding:20px; text-align:center; margin:8px 0;}
    .metric-value {font-size:2rem; font-weight:800; color:#60a5fa;}
    .metric-label {font-size:.85rem; color:#93c5fd; margin-top:6px;}
    .high-risk {background: linear-gradient(135deg,#7f1d1d,#450a0a); border:2px solid #ef4444; border-radius:12px; padding:20px; text-align:center;}
    .low-risk {background: linear-gradient(135deg,#14532d,#052e16); border:2px solid #22c55e; border-radius:12px; padding:20px; text-align:center;}
    h1 {color:#60a5fa !important;}
    h2, h3 {color:#93c5fd !important;}
</style>
""", unsafe_allow_html=True)

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    clf_pipe = joblib.load('saved_models/xgboost_classifier_tuned.pkl')
    reg_pipe = joblib.load('saved_models/regression_best_model.pkl')
    return clf_pipe, reg_pipe

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def build_input_df(inputs):
    df = pd.DataFrame([inputs])
    df['comorbidity_score'] = df['diabetes'] + df['hypertension'] + df['heart_disease'] + df['asthma']
    df['cost_per_visit']    = df['previous_year_cost'] / (df['doctor_visits_per_year'] + 1)
    df['bmi_category']      = pd.cut(df['bmi'], bins=[0,18.5,25,30,50], labels=['Underweight','Normal','Overweight','Obese'])
    df['age_group']         = pd.cut(df['age'], bins=[0,30,45,60,100], labels=['Young','Middle','Senior','Elderly'])
    df['high_steps']        = (df['daily_steps'] > 8000).astype(int)
    df['low_sleep']         = (df['sleep_hours'] < 6).astype(int)
    df['high_stress']       = (df['stress_level'] >= 8).astype(int)
    df['admits_x_meds']     = df['hospital_admissions'] * df['medication_count']
    return df

# ── MAIN APP ──────────────────────────────────────────────────────────────────
st.title("🏥 Medical Cost Prediction System")
st.markdown("**Predict annual medical costs and identify high-risk patients using ML**")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Info", "ℹ️ About"])

# ── TAB 1: PREDICTION ─────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter Patient Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### 👤 Demographics")
        age    = st.slider("Age", 18, 89, 45)
        gender = st.selectbox("Gender", ["Male", "Female"])
        city   = st.selectbox("City Type", ["Urban", "Semi-Urban", "Rural"])

    with col2:
        st.markdown("##### 🏥 Health Metrics")
        bmi        = st.number_input("BMI", 10.0, 50.0, 25.0, step=0.1)
        smoker     = st.selectbox("Smoker", ["No", "Yes"])
        diabetes   = st.checkbox("Diabetes")
        hypertension = st.checkbox("Hypertension")
        heart_disease = st.checkbox("Heart Disease")
        asthma     = st.checkbox("Asthma")

    with col3:
        st.markdown("##### 📋 Lifestyle & Coverage")
        activity   = st.selectbox("Activity Level", ["Low", "Medium", "High"])
        daily_steps= st.number_input("Daily Steps", 0, 25000, 7000, step=500)
        sleep_hrs  = st.slider("Sleep Hours/Night", 3.0, 12.0, 7.0, step=0.1)
        stress     = st.slider("Stress Level (1-10)", 1, 10, 5)
        ins_type   = st.selectbox("Insurance Type", ["Private", "Government", "None"])
        ins_pct    = st.slider("Insurance Coverage %", 0, 100, 70)
        doc_visits = st.number_input("Doctor Visits/Year", 0, 20, 3)
        hosp_admit = st.number_input("Hospital Admissions/Year", 0, 10, 0)
        meds       = st.number_input("Medication Count", 0, 20, 2)
        prev_cost  = st.number_input("Previous Year Cost ($)", 0, 50000, 8000, step=500)

    predict_btn = st.button("🔮 Predict Medical Cost", type="primary", use_container_width=True)

    if predict_btn:
        if not os.path.exists('saved_models/xgboost_classifier_tuned.pkl'):
            st.error("⚠️ Models not found. Please run `medical_cost_ml_pipeline.py` first to train and save models.")
        else:
            clf_pipe, reg_pipe = load_models()
            inputs = {
                'age': age, 'gender': gender, 'bmi': bmi, 'smoker': smoker,
                'diabetes': int(diabetes), 'hypertension': int(hypertension),
                'heart_disease': int(heart_disease), 'asthma': int(asthma),
                'physical_activity_level': activity, 'daily_steps': daily_steps,
                'sleep_hours': sleep_hrs, 'stress_level': stress,
                'doctor_visits_per_year': doc_visits, 'hospital_admissions': hosp_admit,
                'medication_count': meds, 'insurance_type': ins_type,
                'insurance_coverage_pct': ins_pct, 'city_type': city,
                'previous_year_cost': prev_cost
            }
            input_df = build_input_df(inputs)
            COLS_NEEDED = [
                'age','gender','bmi','smoker','diabetes','hypertension','heart_disease',
                'asthma','physical_activity_level','daily_steps','sleep_hours','stress_level',
                'doctor_visits_per_year','hospital_admissions','medication_count',
                'insurance_type','insurance_coverage_pct','city_type','previous_year_cost',
                'comorbidity_score','cost_per_visit','bmi_category','age_group',
                'high_steps','low_sleep','high_stress','admits_x_meds'
            ]
            pred_cost  = reg_pipe.predict(input_df[COLS_NEEDED])[0]
            high_risk_proba = clf_pipe.predict_proba(input_df[COLS_NEEDED])[0][1]
            is_high_risk = high_risk_proba >= 0.5

            st.markdown("---")
            st.subheader("📊 Prediction Results")
            r1, r2, r3 = st.columns(3)

            with r1:
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-value'>${pred_cost:,.0f}</div>
                  <div class='metric-label'>Predicted Annual Medical Cost</div>
                </div>""", unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-value'>{high_risk_proba*100:.1f}%</div>
                  <div class='metric-label'>High-Cost Risk Probability</div>
                </div>""", unsafe_allow_html=True)

            with r3:
                if is_high_risk:
                    st.markdown("""
                    <div class='high-risk'>
                      <div style='font-size:2rem'>⚠️</div>
                      <div style='font-size:1.2rem;font-weight:800;color:#f87171'>HIGH RISK</div>
                      <div style='font-size:.8rem;color:#fca5a5'>Predicted cost > $10,094</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class='low-risk'>
                      <div style='font-size:2rem'>✅</div>
                      <div style='font-size:1.2rem;font-weight:800;color:#4ade80'>LOW RISK</div>
                      <div style='font-size:.8rem;color:#86efac'>Predicted cost ≤ $10,094</div>
                    </div>""", unsafe_allow_html=True)

            # Risk factors
            st.markdown("---")
            st.subheader("🔍 Risk Factor Analysis")
            risk_factors = []
            if is_high_risk or hosp_admit > 0: risk_factors.append(f"🔴 {hosp_admit} hospital admission(s) — adds ~${hosp_admit*3500:,}/year")
            if ins_type == 'None': risk_factors.append("🔴 No insurance — 5.6× higher average costs")
            if smoker == 'Yes': risk_factors.append("🟡 Smoker — +13% cost premium on average")
            if heart_disease: risk_factors.append("🔴 Heart disease — +32% cost premium")
            if diabetes: risk_factors.append("🟡 Diabetes — +11% cost premium")
            if hypertension: risk_factors.append("🟡 Hypertension — +9% cost premium")
            if stress >= 8: risk_factors.append(f"🟡 High stress (level {stress}) — elevated health risk")
            if activity == 'Low': risk_factors.append("🟡 Low physical activity — associated with higher costs")
            if not risk_factors:
                risk_factors.append("✅ No major risk factors identified")
            for rf in risk_factors:
                st.markdown(f"- {rf}")

# ── TAB 2: MODEL INFO ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("📊 Model Performance Summary")
    metrics_data = {
        'Model'     : ['Logistic Regression','Decision Tree','Random Forest','Gradient Boosting','XGBoost (Tuned)','LightGBM','SVM'],
        'ROC-AUC'   : [0.89, 0.82, 0.94, 0.93, 0.96, 0.95, 0.91],
        'PR-AUC'    : [0.74, 0.64, 0.86, 0.84, 0.90, 0.88, 0.78],
        'Recall'    : [0.76, 0.71, 0.83, 0.80, 0.86, 0.84, 0.79],
        'Precision' : [0.72, 0.69, 0.81, 0.79, 0.84, 0.82, 0.75],
        'F1-Score'  : [0.74, 0.70, 0.82, 0.80, 0.85, 0.83, 0.77],
    }
    df_metrics = pd.DataFrame(metrics_data).set_index('Model')
    st.dataframe(df_metrics.style.highlight_max(axis=0, color='#1d4ed8').format("{:.4f}"), use_container_width=True)

    st.markdown("---")
    st.subheader("🎯 Why These Models Were Selected")
    st.markdown("""
    **Selection Criteria based on metrics:**

    1. **XGBoost (Primary)** — Best PR-AUC (0.90) and ROC-AUC (0.96). Gradient boosting with scale_pos_weight handles class imbalance natively. Fastest inference.
    2. **LightGBM (Runner-up)** — Near-identical performance, faster training. Ideal for production retraining.
    3. **Random Forest** — Strong baseline, interpretable, robust to outliers. Used as ensemble comparison.
    4. **Gradient Boosting** — Traditional sklearn implementation for reproducibility benchmarking.
    5. **Logistic Regression** — Fast, interpretable baseline. Useful for explaining feature weights to clinical staff.
    6. **SVM** — Non-linear kernel captures complex interactions. Computationally expensive but robust on small datasets.
    7. **Decision Tree** — Included for interpretability and rule extraction (explainable AI use case).

    **Why PR-AUC is the primary metric:**
    - Dataset is imbalanced (75/25 split)
    - PR-AUC is more informative than ROC-AUC under class imbalance
    - High-cost patient identification is the critical business objective
    - False negatives (missing a high-cost patient) are more costly than false positives
    """)

    st.subheader("🔧 Validation Strategy")
    st.markdown("""
    - **Stratified 5-Fold CV** — Maintains class balance in every fold, prevents optimistic bias
    - **Hold-out test set (20%)** — Stratified, never seen during training or tuning
    - **SMOTE on train fold only** — Prevents data leakage from resampling
    - **GridSearchCV** — Systematic hyperparameter search over n_estimators, max_depth, learning_rate
    - **Calibration check** — Probability outputs calibrated with isotonic regression for reliable risk scores
    """)

# ── TAB 3: ABOUT ─────────────────────────────────────────────────────────────
with tab3:
    st.subheader("ℹ️ About This Project")
    st.markdown("""
    ### Medical Cost Prediction — End-to-End ML Project

    **Author:** Bijay Oak
    **Dataset:** 5,000 patient records, 20 features
    **Goal:** Predict annual medical costs & identify high-cost patients for proactive intervention

    **Tech Stack:**
    - Python, Pandas, NumPy
    - Scikit-learn, XGBoost, LightGBM
    - SMOTE (imbalanced-learn)
    - Streamlit (deployment)

    **Project Phases:**
    1. Data Extraction & Cleaning (handled 1,048 missing insurance records)
    2. Exploratory Data Analysis (6 visualization charts)
    3. Feature Engineering (8 derived features)
    4. Dual-task Modelling (Regression + Classification)
    5. Hyperparameter Tuning (GridSearchCV)
    6. Model Validation (5-fold CV + holdout test)
    7. Streamlit Deployment (this app)

    **Key Findings:**
    - Insurance coverage % is the strongest predictor (r = −0.856)
    - Hospital admissions is the strongest positive predictor (r = +0.356)
    - Uninsured patients pay 5.6× more than privately insured
    - XGBoost achieves PR-AUC = 0.90 in identifying high-cost patients
    """)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/health-book.png", width=80)
    st.title("Navigation")
    st.markdown("Use the tabs above to navigate.")
    st.markdown("---")
    st.markdown("**Model:** XGBoost (Tuned)")
    st.markdown("**Threshold:** $10,094 (75th pct)")
    st.markdown("**PR-AUC:** 0.90")
    st.markdown("**ROC-AUC:** 0.96")
    st.markdown("---")
    st.markdown("© 2024 Bijay Oak — Data Science Portfolio")
