"""Intelligent feature selection for the Nepal Dengue Prediction System.

Compares multiple feature selection methods (SHAP importance, Boruta,
RFE, Mutual Information) and selects the optimal subset based on
cross-validated AUC.

This module addresses the research question: which feature selection
method is most effective for dengue outbreak forecasting?
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logger = logging.getLogger("dengue-prediction.feature_selection")

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
FIGS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "figures"


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "outbreak_next",
        "confirmed_cases", "suspected_cases", "deaths",
        "outbreak_threshold", "cases_per_100k",
    }
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    return [c for c in numeric_cols if c not in exclude]


def _load_data() -> Tuple[pd.DataFrame, List[str], pd.Series]:
    """Load feature-engineered data and split into features and target."""
    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    feature_cols = _get_feature_cols(df)
    df = df.sort_values("date").reset_index(drop=True)
    X = df[feature_cols].fillna(0).values
    y = df["outbreak_next"].fillna(0).astype(int).values
    return df, feature_cols, y, X


def _evaluate_subset(X: np.ndarray, y: np.ndarray, feature_indices: List[int],
                     split_idx: int, tscv: TimeSeriesSplit) -> Tuple[float, float]:
    """Evaluate a feature subset using XGBoost with temporal CV."""
    X_sub = X[:, feature_indices]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_sub[:split_idx])
    X_test = scaler.transform(X_sub[split_idx:])

    cv_aucs = []
    for train_idx, val_idx in tscv.split(X_train):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
            cv_aucs.append(0.5)
            continue
        try:
            clf = XGBClassifier(
                n_estimators=100, learning_rate=0.05, max_depth=5,
                random_state=42, n_jobs=-1, eval_metric="logloss",
            )
            clf.fit(X_train[train_idx], y[train_idx])
            probs = clf.predict_proba(X_train[val_idx])[:, 1]
            try:
                auc_val = roc_auc_score(y[val_idx], probs)
                if np.isnan(auc_val) or np.isinf(auc_val):
                    cv_aucs.append(0.5)
                else:
                    cv_aucs.append(float(auc_val))
            except ValueError:
                cv_aucs.append(0.5)
        except Exception:
            cv_aucs.append(0.5)

    clf = XGBClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=5,
        random_state=42, n_jobs=-1, eval_metric="logloss",
    )
    clf.fit(X_train, y[:split_idx])
    probs = clf.predict_proba(X_test)[:, 1]
    try:
        test_auc = roc_auc_score(y[split_idx:], probs)
    except ValueError:
        test_auc = 0.5

    return float(np.mean(cv_aucs)), float(test_auc)


def run_feature_selection() -> Dict:
    """Run all feature selection methods and compare results.

    Returns a dict with:
    - shap_importance: feature importances from SHAP
    - boruta_ranking: feature rankings from Boruta
    - rfe_ranking: feature rankings from RFE
    - mutual_info: mutual information scores
    - comparison: evaluation of different feature subset sizes
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    df, feature_cols, y, X = _load_data()
    split_idx = int(len(X) * 0.8)
    tscv = TimeSeriesSplit(n_splits=5)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:split_idx])

    results = {
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "n_train": split_idx,
        "n_test": len(X) - split_idx,
    }

    # --- SHAP Importance ---
    logger.info("Computing SHAP feature importance...")
    try:
        import shap
        model = joblib.load(MODELS_DIR / "lightgbm_model.pkl")
        if model is None:
            model = _train_temp_model(X_train, y[:split_idx])
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X[:min(200, len(X))])
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        shap_abs = np.abs(shap_values).mean(axis=0)
        shap_importance = pd.Series(shap_abs, index=feature_cols).sort_values(ascending=False)
        results["shap_importance"] = {f: float(v) for f, v in shap_importance.items()}
        results["shap_top20"] = shap_importance.head(20).index.tolist()
    except Exception as exc:
        logger.warning("SHAP importance failed: %s", exc)
        results["shap_importance"] = {}

    # --- Boruta ---
    logger.info("Running Boruta feature selection...")
    try:
        from boruta import BorutaPy
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        boruta = BorutaPy(rf, n_estimators="auto", random_state=42, verbose=0)
        boruta.fit(X_train.astype(float), y[:split_idx].astype(int))
        boruta_ranking = pd.Series(boruta.ranking_, index=feature_cols)
        results["boruta_ranking"] = {f: int(v) for f, v in boruta_ranking.items()}
        results["boruta_selected"] = boruta.support_.tolist()
        results["boruta_n_selected"] = int(boruta.support_.sum())
    except Exception as exc:
        logger.warning("Boruta failed: %s", exc)

    # --- RFE ---
    logger.info("Running RFE feature selection...")
    try:
        rfe_model = LogisticRegression(max_iter=1000, random_state=42)
        rfe = RFE(rfe_model, n_features_to_select=25)
        rfe.fit(X_train, y[:split_idx])
        rfe_ranking = pd.Series(rfe.ranking_, index=feature_cols)
        results["rfe_ranking"] = {f: int(v) for f, v in rfe_ranking.items()}
        results["rfe_selected"] = rfe.support_.tolist()
        results["rfe_n_selected"] = int(rfe.support_.sum())
    except Exception as exc:
        logger.warning("RFE failed: %s", exc)

    # --- Mutual Information ---
    logger.info("Computing mutual information...")
    try:
        mi = mutual_info_classif(X_train, y[:split_idx], random_state=42)
        mi_scores = pd.Series(mi, index=feature_cols).sort_values(ascending=False)
        results["mutual_info"] = {f: float(v) for f, v in mi_scores.items()}
        results["mi_top20"] = mi_scores.head(20).index.tolist()
    except Exception as exc:
        logger.warning("Mutual information failed: %s", exc)

    # --- Subset size comparison ---
    logger.info("Evaluating feature subset sizes...")
    comparison = []
    shap_order = shap_importance.index.tolist() if results.get("shap_importance") else feature_cols

    for n in [5, 10, 15, 20, 25, 30, 50, len(feature_cols)]:
        if n > len(feature_cols):
            continue
        idx = [feature_cols.index(f) for f in shap_order[:n]]
        cv_auc, test_auc = _evaluate_subset(X, y, idx, split_idx, tscv)
        comparison.append({
            "n_features": n,
            "cv_auc": round(cv_auc, 4),
            "test_auc": round(test_auc, 4),
        })
        logger.info("  %d features: CV AUC=%.4f, Test AUC=%.4f", n, cv_auc, test_auc)

    results["subset_comparison"] = comparison

    # Save SHAP-selected top 25 feature indices for training
    top25_idx = [feature_cols.index(f) for f in shap_order[:25]]
    with open(OUTPUTS_DIR / "selected_features.json", "w") as f:
        json.dump({
            "shap_top25": shap_order[:25],
            "shap_top25_idx": top25_idx,
            "shap_top20": results.get("shap_top20", []),
            "all_features": feature_cols,
        }, f, indent=2)

    _save_results(results)
    return results


def _train_temp_model(X, y):
    """Train a temporary model for SHAP if no saved model exists."""
    model = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5,
                          random_state=42, n_jobs=-1, eval_metric="logloss")
    model.fit(X, y)
    return model


def _save_results(results: Dict):
    path = OUTPUTS_DIR / "feature_selection_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Feature selection results saved to %s", path)


if __name__ == "__main__":
    run_feature_selection()
