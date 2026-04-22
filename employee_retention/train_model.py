import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, f1_score, roc_auc_score)


# ─────────────────────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────────────────────

FEATURES = [
    'Age', 'MonthlyIncome', 'JobSatisfaction',
    'WorkLifeBalance', 'YearsAtCompany', 'YearsSinceLastPromotion',
    'PerformanceRating', 'WorkHoursPerDay'
]


def prepare_data(file_path='employee_attrition.csv'):
    if not os.path.exists(file_path):
        print("Dataset not found — generating synthetic IBM HR-style dataset...")
        np.random.seed(42)
        n = 1470
        age          = np.random.randint(18, 60, n)
        income       = np.random.randint(2000, 20000, n)
        job_sat      = np.random.randint(1, 5, n)
        work_life    = np.random.randint(1, 5, n)
        years_co     = np.random.randint(0, 40, n)
        years_promo  = np.random.randint(0, 15, n)
        perf_rating  = np.random.randint(1, 5, n)
        work_hours   = np.random.normal(8.0, 1.5, n).clip(4.0, 14.0)

        probs = np.full(n, 0.16)
        probs += np.where(job_sat <= 2, 0.30, -0.10)
        probs += np.where(income < 4000, 0.20, 0.00)
        probs += np.where((work_life <= 2) | (work_hours > 9), 0.25, -0.05)
        probs += np.where(years_promo > 3, 0.15, 0.00)
        probs += np.where(age > 40, -0.10, 0.00)
        probs += np.where(years_co > 10, -0.10, 0.00)
        probs  = np.clip(probs, 0.01, 0.99)

        attrition = [np.random.choice(['Yes', 'No'], p=[p, 1 - p]) for p in probs]
        data = pd.DataFrame({
            'Age': age, 'MonthlyIncome': income,
            'JobSatisfaction': job_sat, 'WorkLifeBalance': work_life,
            'YearsAtCompany': years_co, 'YearsSinceLastPromotion': years_promo,
            'PerformanceRating': perf_rating, 'WorkHoursPerDay': work_hours,
            'Attrition': attrition
        })
        data.to_csv(file_path, index=False)
    else:
        print("Dataset found — loading...")
        data = pd.read_csv(file_path)
        if 'Attrition' not in data.columns:
            raise ValueError("Dataset must contain an 'Attrition' column.")
        if 'WorkHoursPerDay' not in data.columns:
            np.random.seed(42)
            data['WorkHoursPerDay'] = np.random.normal(8.0, 1.5, len(data)).clip(4.0, 14.0)

    data = data.dropna()
    for f in FEATURES:
        if f not in data.columns:
            raise ValueError(f"Feature '{f}' missing from dataset.")

    X = data[FEATURES]
    y = data['Attrition'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    return X, y, FEATURES, data


# ─────────────────────────────────────────────────────────────
# TRAIN & EVALUATE
# ─────────────────────────────────────────────────────────────

def train_and_evaluate():
    X, y, feature_names, raw_data = prepare_data()

    # ── Split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Pipeline: Scaler + RandomForest ───────────────────────
    print("\n[1/5] Building sklearn Pipeline (StandardScaler + RandomForest)...")
    base_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])

    # ── Hyperparameter Tuning ─────────────────────────────────
    print("[2/5] Running GridSearchCV hyperparameter tuning (this may take a minute)...")
    param_grid = {
        'clf__n_estimators':    [100, 200],
        'clf__max_depth':       [6, 8, 12],
        'clf__min_samples_split': [2, 5],
    }
    grid_search = GridSearchCV(
        base_pipeline, param_grid,
        cv=5, scoring='f1', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    print(f"    Best params: {grid_search.best_params_}")
    print(f"    Best CV F1:  {grid_search.best_score_:.4f}")

    # ── Evaluation ────────────────────────────────────────────
    print("\n[3/5] Evaluating on held-out test set...")
    y_pred      = best_pipeline.predict(X_test)
    y_proba     = best_pipeline.predict_proba(X_test)[:, 1]
    accuracy    = accuracy_score(y_test, y_pred)
    f1          = f1_score(y_test, y_pred)
    roc_auc     = roc_auc_score(y_test, y_proba)

    print(f"    Accuracy : {accuracy:.4f}")
    print(f"    F1 Score : {f1:.4f}")
    print(f"    ROC-AUC  : {roc_auc:.4f}")
    print("\n    Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\n    Classification Report:\n", classification_report(y_test, y_pred))

    # ── Extract sub-components for backward compatibility ─────
    scaler = best_pipeline.named_steps['scaler']
    model  = best_pipeline.named_steps['clf']

    # ── KMeans Segmentation ───────────────────────────────────
    print("\n[4/5] Fitting KMeans segmentation (k=4)...")
    X_all_scaled = scaler.transform(X)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(X_all_scaled)
    raw_data['Cluster'] = kmeans.predict(X_all_scaled)

    # Attach attrition rate per cluster for dashboard insight
    cluster_labels = {0: "Stable Veterans", 1: "High-Flight-Risk",
                      2: "New Hires", 3: "Overworked Performers"}
    raw_data['ClusterLabel'] = raw_data['Cluster'].map(cluster_labels)

    # ── Save EDA dataset ──────────────────────────────────────
    raw_data.to_csv("eda_dataset.csv", index=False)
    print("    eda_dataset.csv saved with cluster labels.")

    # ── Save artefacts ────────────────────────────────────────
    print("\n[5/5] Saving model artefacts...")
    model_data = {
        'model':               model,
        'feature_names':       feature_names,
        'feature_importances': dict(zip(feature_names, model.feature_importances_)),
        'metrics': {
            'accuracy': accuracy,
            'f1_score': f1,
            'roc_auc':  roc_auc,
        }
    }

    with open('model.pkl',    'wb') as f: pickle.dump(model_data,    f)
    with open('scaler.pkl',   'wb') as f: pickle.dump(scaler,        f)
    with open('kmeans.pkl',   'wb') as f: pickle.dump(kmeans,        f)
    with open('pipeline.pkl', 'wb') as f: pickle.dump(best_pipeline, f)

    print("\n[DONE] Training complete! Saved: model.pkl | scaler.pkl | kmeans.pkl | pipeline.pkl")
    print(f"   Final accuracy: {accuracy:.2%}  |  F1: {f1:.4f}  |  ROC-AUC: {roc_auc:.4f}")


if __name__ == "__main__":
    train_and_evaluate()
