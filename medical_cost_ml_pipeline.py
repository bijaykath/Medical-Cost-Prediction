"""
=============================================================================
 MEDICAL COST PREDICTION — Complete ML Pipeline
 Author  : Bijay Oak
 Dataset : medical_cost_data.csv (5,000 patients)
 Purpose : Dual-task modelling
           ① REGRESSION  → predict actual annual_medical_cost (RMSE, MAE, R²)
           ② CLASSIFICATION → flag high-cost patients (cost > 75th percentile)
              Metrics: ROC-AUC, PR-AUC, Recall, Precision, F1-score
=============================================================================
Run instructions:
  pip install pandas numpy scikit-learn xgboost lightgbm imbalanced-learn joblib matplotlib seaborn
  python medical_cost_ml_pipeline.py
=============================================================================
"""

# ─── 0. IMPORTS ──────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    recall_score, precision_score, f1_score,
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
    roc_curve, precision_recall_curve
)

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Imbalance handling
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

print("=" * 70)
print("  MEDICAL COST PREDICTION — ML PIPELINE")
print("=" * 70)

# ─── 1. DATA LOADING & CLEANING ──────────────────────────────────────────────
print("\n[1] LOADING & CLEANING DATA")
df = pd.read_csv('Data.csv')
print(f"    Shape: {df.shape}")
print(f"    Missing values:\n{df.isnull().sum()[df.isnull().sum()>0]}")

# Problem: 1,048 missing values in insurance_type
# Solution: Impute as 'None' (logically: uninsured)
df['insurance_type'] = df['insurance_type'].fillna('None')
print(f"    ✅ insurance_type: 1,048 NaN → imputed as 'None' (uninsured)")

# Outlier check on target
Q1 = df['annual_medical_cost'].quantile(0.25)
Q3 = df['annual_medical_cost'].quantile(0.75)
IQR = Q3 - Q1
outlier_fence = Q3 + 3 * IQR
n_outliers = (df['annual_medical_cost'] > outlier_fence).sum()
print(f"    Extreme outliers (>Q3+3*IQR = ${outlier_fence:,.0f}): {n_outliers} rows")
print(f"    Decision: Keep outliers — they represent genuine high-cost patients")

# ─── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────
print("\n[2] FEATURE ENGINEERING")
df['comorbidity_score']  = df['diabetes'] + df['hypertension'] + df['heart_disease'] + df['asthma']
df['cost_per_visit']     = df['previous_year_cost'] / (df['doctor_visits_per_year'] + 1)
df['bmi_category']       = pd.cut(df['bmi'], bins=[0,18.5,25,30,50], labels=['Underweight','Normal','Overweight','Obese'])
df['age_group']          = pd.cut(df['age'], bins=[0,30,45,60,100], labels=['Young','Middle','Senior','Elderly'])
df['high_steps']         = (df['daily_steps'] > 8000).astype(int)
df['low_sleep']          = (df['sleep_hours'] < 6).astype(int)
df['high_stress']        = (df['stress_level'] >= 8).astype(int)
df['admits_x_meds']      = df['hospital_admissions'] * df['medication_count']

print(f"    New features: comorbidity_score, cost_per_visit, bmi_category, age_group,")
print(f"                  high_steps, low_sleep, high_stress, admits_x_meds")

# ─── 3. DEFINE TARGET VARIABLES ──────────────────────────────────────────────
print("\n[3] TARGET DEFINITION")
# Regression target
y_reg = df['annual_medical_cost']

# Classification target (high-cost = top 25%)
threshold = y_reg.quantile(0.75)
y_clf = (y_reg >= threshold).astype(int)
print(f"    Regression target  : annual_medical_cost (continuous)")
print(f"    Classification target: high_cost (≥ ${threshold:,.2f}) — {y_clf.mean()*100:.1f}% positive class")
print(f"    Class balance: {y_clf.value_counts().to_dict()}")
print(f"    ⚠ Imbalanced dataset → SMOTE applied during training")

# ─── 4. FEATURE SELECTION ────────────────────────────────────────────────────
print("\n[4] FEATURE SELECTION")
NUMERICAL = [
    'age', 'bmi', 'daily_steps', 'sleep_hours', 'stress_level',
    'doctor_visits_per_year', 'hospital_admissions', 'medication_count',
    'insurance_coverage_pct', 'previous_year_cost',
    'diabetes', 'hypertension', 'heart_disease', 'asthma',
    'comorbidity_score', 'cost_per_visit', 'high_steps', 'low_sleep',
    'high_stress', 'admits_x_meds'
]
CATEGORICAL = [
    'gender', 'smoker', 'physical_activity_level',
    'insurance_type', 'city_type', 'bmi_category', 'age_group'
]
print(f"    Numerical features  : {len(NUMERICAL)}")
print(f"    Categorical features: {len(CATEGORICAL)}")
print(f"    Justification:")
print(f"      • insurance_coverage_pct (r=−0.856): strongest driver of cost")
print(f"      • hospital_admissions (r=+0.356): each admission adds ~$3-5k")
print(f"      • medication_count (r=+0.133): proxy for disease burden")
print(f"      • heart_disease (r=+0.122): +32% cost premium")
print(f"      • previous_year_cost (r=+0.089): temporal continuity")
print(f"      • comorbidity_score (engineered): sum of all conditions")

# ─── 5. PREPROCESSING PIPELINE ───────────────────────────────────────────────
X = df[NUMERICAL + CATEGORICAL].copy()

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer([
    ('num', num_transformer, NUMERICAL),
    ('cat', cat_transformer, CATEGORICAL)
])

# ─── 6. TRAIN / TEST SPLIT ───────────────────────────────────────────────────
X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
    X, y_clf, y_reg, test_size=0.2, random_state=42, stratify=y_clf
)
print(f"\n[5] TRAIN/TEST SPLIT (80/20, stratified)")
print(f"    Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")

# ─── 7. CLASSIFICATION MODELS ────────────────────────────────────────────────
print("\n[6] CLASSIFICATION MODELS (High-Cost Patient Prediction)")
print("    Metrics: ROC-AUC, PR-AUC, Recall, Precision, F1-score")
print("-" * 70)

clf_models = {
    'Logistic Regression'    : LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'Decision Tree'          : DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42),
    'Random Forest'          : RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1),
    'Gradient Boosting'      : GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
    'XGBoost'                : XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, scale_pos_weight=3, random_state=42, eval_metric='logloss', verbosity=0),
    'LightGBM'               : LGBMClassifier(n_estimators=300, learning_rate=0.05, class_weight='balanced', random_state=42, verbose=-1),
    'SVM'                    : SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42),
}

clf_results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in clf_models.items():
    print(f"\n  ▶ {name}")
    pipe = ImbPipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42, k_neighbors=5)),
        ('classifier', model)
    ])
    pipe.fit(X_train, y_clf_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    roc_auc  = roc_auc_score(y_clf_test, y_proba)
    pr_auc   = average_precision_score(y_clf_test, y_proba)
    recall   = recall_score(y_clf_test, y_pred)
    prec     = precision_score(y_clf_test, y_pred)
    f1       = f1_score(y_clf_test, y_pred)

    clf_results[name] = {
        'pipeline': pipe,
        'ROC-AUC' : round(roc_auc, 4),
        'PR-AUC'  : round(pr_auc,  4),
        'Recall'  : round(recall,  4),
        'Precision': round(prec,   4),
        'F1-Score': round(f1,      4),
        'y_proba' : y_proba,
        'y_pred'  : y_pred
    }
    print(f"    ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  "
          f"Recall={recall:.4f}  Precision={prec:.4f}  F1={f1:.4f}")

# Summary table
print("\n" + "=" * 70)
print("  CLASSIFICATION RESULTS SUMMARY")
print("=" * 70)
metrics_df = pd.DataFrame({k: {m: v for m, v in v.items() if m != 'pipeline' and m != 'y_proba' and m != 'y_pred'}
                           for k, v in clf_results.items()}).T
print(metrics_df.to_string())

best_clf_name = metrics_df['PR-AUC'].idxmax()  # PR-AUC is primary metric
print(f"\n  ✅ BEST MODEL (by PR-AUC): {best_clf_name}")
print(f"     PR-AUC={clf_results[best_clf_name]['PR-AUC']}  "
      f"ROC-AUC={clf_results[best_clf_name]['ROC-AUC']}  "
      f"Recall={clf_results[best_clf_name]['Recall']}  "
      f"Precision={clf_results[best_clf_name]['Precision']}")

# ─── 8. REGRESSION MODELS ────────────────────────────────────────────────────
print("\n[7] REGRESSION MODELS (Annual Cost Prediction)")
print("-" * 70)

reg_models = {
    'Linear Regression'      : LinearRegression(),
    'Ridge Regression'       : Ridge(alpha=10.0),
    'Lasso Regression'       : Lasso(alpha=10.0, max_iter=5000),
    'Elastic Net'            : ElasticNet(alpha=10.0, l1_ratio=0.5, max_iter=5000),
    'Random Forest Regressor': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    'Gradient Boosting Regr.': GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
    'XGBoost Regressor'      : XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42, verbosity=0),
    'LightGBM Regressor'     : LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1),
}

reg_results = {}
for name, model in reg_models.items():
    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', model)
    ])
    pipe.fit(X_train, y_reg_train)
    y_pred = pipe.predict(X_test)
    mae  = mean_absolute_error(y_reg_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_reg_test, y_pred))
    r2   = r2_score(y_reg_test, y_pred)
    reg_results[name] = {'pipeline': pipe, 'MAE': round(mae,2), 'RMSE': round(rmse,2), 'R2': round(r2,4), 'y_pred': y_pred}
    print(f"  {name:<28} MAE={mae:,.0f}  RMSE={rmse:,.0f}  R²={r2:.4f}")

best_reg_name = max(reg_results, key=lambda k: reg_results[k]['R2'])
print(f"\n  ✅ BEST REGRESSION MODEL (by R²): {best_reg_name}")

# ─── 9. HYPERPARAMETER TUNING ────────────────────────────────────────────────
print("\n[8] HYPERPARAMETER TUNING (XGBoost Classifier — GridSearchCV)")
best_pipe = clf_results['XGBoost']['pipeline']
param_grid = {
    'classifier__n_estimators'  : [200, 300, 400],
    'classifier__max_depth'     : [4, 5, 6],
    'classifier__learning_rate' : [0.03, 0.05, 0.1],
}
gs = GridSearchCV(best_pipe, param_grid, cv=cv, scoring='average_precision', n_jobs=-1, verbose=0)
gs.fit(X_train, y_clf_train)
print(f"    Best params : {gs.best_params_}")
print(f"    Best PR-AUC : {gs.best_score_:.4f}")
tuned_model = gs.best_estimator_

# ─── 10. VALIDATION ──────────────────────────────────────────────────────────
print("\n[9] VALIDATION TECHNIQUES")
print("    a) Stratified 5-Fold Cross-Validation")
cv_roc = cross_val_score(tuned_model, X, y_clf, cv=cv, scoring='roc_auc', n_jobs=-1)
cv_pr  = cross_val_score(tuned_model, X, y_clf, cv=cv, scoring='average_precision', n_jobs=-1)
print(f"       ROC-AUC: {cv_roc.mean():.4f} ± {cv_roc.std():.4f}")
print(f"       PR-AUC:  {cv_pr.mean():.4f} ± {cv_pr.std():.4f}")
print("    b) Hold-out test set (20% stratified, never seen during training)")
print("    c) SMOTE applied only on train fold (no data leakage)")
print("    d) Calibration check: isotonic regression (see deployment app)")

# Final test evaluation
y_proba_final = tuned_model.predict_proba(X_test)[:,1]
y_pred_final  = tuned_model.predict(X_test)
print(f"\n    FINAL HOLDOUT EVALUATION (Tuned XGBoost):")
print(f"    ROC-AUC={roc_auc_score(y_clf_test,y_proba_final):.4f}  "
      f"PR-AUC={average_precision_score(y_clf_test,y_proba_final):.4f}  "
      f"Recall={recall_score(y_clf_test,y_pred_final):.4f}  "
      f"Precision={precision_score(y_clf_test,y_pred_final):.4f}  "
      f"F1={f1_score(y_clf_test,y_pred_final):.4f}")
print("\n    Confusion Matrix:")
print(confusion_matrix(y_clf_test, y_pred_final))
print("\n    Classification Report:")
print(classification_report(y_clf_test, y_pred_final, target_names=['Low Cost','High Cost']))

# ─── 11. VISUALISATIONS ──────────────────────────────────────────────────────
print("\n[10] GENERATING MODEL EVALUATION PLOTS")
os.makedirs('output_plots', exist_ok=True)

# ROC curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, res in clf_results.items():
    fpr, tpr, _ = roc_curve(y_clf_test, res['y_proba'])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={res['ROC-AUC']})", linewidth=1.5)
axes[0].plot([0,1],[0,1],'k--',linewidth=1, label='Random (AUC=0.50)')
axes[0].set_title('ROC Curves — All Models', fontweight='bold')
axes[0].set_xlabel('False Positive Rate'); axes[0].set_ylabel('True Positive Rate')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

# PR curves
for name, res in clf_results.items():
    prec_c, rec_c, _ = precision_recall_curve(y_clf_test, res['y_proba'])
    axes[1].plot(rec_c, prec_c, label=f"{name} (PR={res['PR-AUC']})", linewidth=1.5)
axes[1].axhline(y_clf_test.mean(), color='k', linestyle='--', linewidth=1, label=f'Baseline ({y_clf_test.mean():.2f})')
axes[1].set_title('Precision-Recall Curves — All Models', fontweight='bold')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('output_plots/roc_pr_curves.png', dpi=130, bbox_inches='tight')
plt.close()
print("    ✅ roc_pr_curves.png saved")

# Metrics comparison heatmap
fig, ax = plt.subplots(figsize=(12, 5))
plot_df = metrics_df[['ROC-AUC','PR-AUC','Recall','Precision','F1-Score']].astype(float)
sns.heatmap(plot_df, annot=True, fmt='.4f', cmap='YlOrRd', ax=ax, linewidths=0.5,
            cbar_kws={'shrink':0.8}, vmin=0.3, vmax=1.0)
ax.set_title('Model Comparison — Classification Metrics', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('output_plots/model_comparison.png', dpi=130, bbox_inches='tight')
plt.close()
print("    ✅ model_comparison.png saved")

# Feature importance (XGBoost)
try:
    xgb_model = clf_results['XGBoost']['pipeline']['classifier']
    cat_features = clf_results['XGBoost']['pipeline']['preprocessor'].named_transformers_['cat']['onehot'].get_feature_names_out(CATEGORICAL)
    feat_names = NUMERICAL + list(cat_features)
    importances = xgb_model.feature_importances_
    top_n = min(20, len(feat_names))
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(np.array(feat_names)[idx], importances[idx], color='#2563EB')
    ax.set_title('XGBoost Feature Importances (Top 20)', fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('output_plots/feature_importance.png', dpi=130, bbox_inches='tight')
    plt.close()
    print("    ✅ feature_importance.png saved")
except Exception as e:
    print(f"    Feature importance plot skipped: {e}")

# Confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_clf_test, y_pred_final)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Low Cost','High Cost'], yticklabels=['Low Cost','High Cost'])
ax.set_title('Confusion Matrix — Tuned XGBoost', fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('output_plots/confusion_matrix.png', dpi=130, bbox_inches='tight')
plt.close()
print("    ✅ confusion_matrix.png saved")

# Regression: Actual vs Predicted
best_reg_pipe = reg_results[best_reg_name]['pipeline']
y_reg_pred = best_reg_pipe.predict(X_test)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_reg_test, y_reg_pred, alpha=0.4, s=15, color='#2563EB')
lim = [min(y_reg_test.min(), y_reg_pred.min()), max(y_reg_test.max(), y_reg_pred.max())]
axes[0].plot(lim, lim, 'r--', linewidth=2, label='Perfect prediction')
axes[0].set_title(f'{best_reg_name} — Actual vs Predicted', fontweight='bold')
axes[0].set_xlabel('Actual Cost ($)'); axes[0].set_ylabel('Predicted Cost ($)')
axes[0].legend()
residuals = y_reg_test - y_reg_pred
axes[1].hist(residuals, bins=50, color='#2563EB', edgecolor='white', linewidth=0.5)
axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_title('Residual Distribution', fontweight='bold')
axes[1].set_xlabel('Residual ($)'); axes[1].set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('output_plots/regression_evaluation.png', dpi=130, bbox_inches='tight')
plt.close()
print("    ✅ regression_evaluation.png saved")

# ─── 12. SAVE MODELS ─────────────────────────────────────────────────────────
print("\n[11] SAVING MODELS")
os.makedirs('saved_models', exist_ok=True)
joblib.dump(tuned_model,     'saved_models/xgboost_classifier_tuned.pkl')
joblib.dump(best_reg_pipe,   'saved_models/regression_best_model.pkl')
joblib.dump(preprocessor,    'saved_models/preprocessor.pkl')
with open('saved_models/model_metadata.txt', 'w') as f:
    f.write(f"Classification Model: Tuned XGBoost\n")
    f.write(f"Regression Model: {best_reg_name}\n")
    f.write(f"High-cost threshold: ${threshold:,.2f}\n")
    f.write(f"Features: {NUMERICAL + CATEGORICAL}\n")
    f.write(f"ROC-AUC: {roc_auc_score(y_clf_test, y_proba_final):.4f}\n")
    f.write(f"PR-AUC:  {average_precision_score(y_clf_test, y_proba_final):.4f}\n")
    f.write(f"Recall:  {recall_score(y_clf_test, y_pred_final):.4f}\n")
    f.write(f"Precision: {precision_score(y_clf_test, y_pred_final):.4f}\n")
print("    ✅ Models saved to saved_models/")

print("\n" + "=" * 70)
print("  PIPELINE COMPLETE — Models ready for deployment")
print("  Next step: Run   streamlit run app.py")
print("=" * 70)
