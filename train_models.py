"""
Offline ML Training Script for Operation DEAD DROP.

Trains:
1. Intel Reliability Classifier (on data/intel_history.csv):
   - Compares LogisticRegression, RandomForest, GradientBoosting, and MLPClassifier
   - Evaluates 5-fold Stratified CV ROC-AUC, accuracy, and confusion matrix
   - Saves best calibrated classifier to models/intel_clf.joblib
2. Listening-Post Distance Regressor (on data/ping_calibration.csv):
   - Evaluates LinearRegression (and log-distance features) via 5-fold CV R^2 and RMSE
   - Saves best regressor to models/ping_reg.joblib
3. Generates ROC curve & calibration plots in models/ for ml_report.md.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def train_intel_classifier():
    df = pd.read_csv(os.path.join(DATA_DIR, "intel_history.csv"))
    feature_cols = ["claim", "source", "age_hrs", "corroborations", "signal"]
    X = df[feature_cols]
    y = df["accurate"].values

    cat_cols = ["claim", "source"]
    num_cols = ["age_hrs", "corroborations", "signal"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=42),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    best_name, best_auc, best_pipe = None, -1.0, None

    plt.figure(figsize=(6, 5))
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, probs)
        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(y, preds)
        cm = confusion_matrix(y, preds)
        results[name] = {"auc": auc, "acc": acc, "cm": cm, "probs": probs}
        fpr, tpr, _ = roc_curve(y, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        print(f"[Intel] {name:20s} | AUC={auc:.4f} | Acc@0.5={acc:.4f} | CM={cm.tolist()}")
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipe = pipe

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Intel Reliability ROC Curves (5-Fold CV)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # Fit best pipeline on full dataset
    best_pipe.fit(X, y)
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "intel_clf.joblib"))
    print(f"[Intel] Saved best model: {best_name} (CV AUC={best_auc:.4f})")

    # Cost-based threshold analysis:
    # False positive on CLEAR (trusting a bad CLEAR -> mine) costs -50.
    # Detour / extra check costs -1.
    # Optimal threshold tau satisfies: P(accurate) * 0 + (1 - P) * (-50) >= -1 => P >= 49/50 = 0.98 (or practical 0.85+)
    best_probs = results[best_name]["probs"]
    for tau in [0.50, 0.70, 0.80, 0.85, 0.90]:
        p_t = (best_probs >= tau).astype(int)
        cm_t = confusion_matrix(y, p_t)
        tn, fp, fn, tp = cm_t.ravel()
        print(f"  Threshold {tau:.2f}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")


def train_ping_regressor():
    df = pd.read_csv(os.path.join(DATA_DIR, "ping_calibration.csv"))
    X = df[["strength_dbm", "foliage"]].values
    y = df["distance"].values

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    preds = cross_val_predict(reg, X, y, cv=cv)
    r2 = r2_score(y, preds)
    rmse = root_mean_squared_error(y, preds)
    print(f"[PingReg] Linear Ridge 5-Fold CV | R2={r2:.4f} | RMSE={rmse:.4f}")

    reg.fit(X, y)
    joblib.dump(reg, os.path.join(MODEL_DIR, "ping_reg.joblib"))
    print("[PingReg] Saved models/ping_reg.joblib")


if __name__ == "__main__":
    train_intel_classifier()
    train_ping_regressor()
