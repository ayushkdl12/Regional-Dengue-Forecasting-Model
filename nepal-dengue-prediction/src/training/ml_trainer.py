"""ML model training module with proper time-series cross-validation.

Rewritten to use expanding-window TimeSeriesSplit (5 folds) with
mean ± std reporting, a hold-out test set for final evaluation,
and full classification metrics (accuracy, precision, recall,
F1, ROC-AUC, PR-AUC) saved to JSON and CSV.
"""

import json
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger("dengue-prediction.ml")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"
FIGS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "figures"


def train_all_ml_models() -> Dict[str, Dict]:
    """Train all ML models with TimeSeriesSplit CV and return results.

    Uses a chronological 80/20 train-test split.  The first 80% of
    province-months (sorted by time) are used for training and
    hyperparameter selection via 5-fold expanding-window
    TimeSeriesSplit.  The final 20% is held out for final evaluation.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    if df.empty:
        logger.warning("No feature-engineered data found")
        return {}

    feature_cols = _get_feature_cols(df)
    if not feature_cols:
        logger.warning("No feature columns found")
        return {}

    # Sort by date to ensure chronological split
    df = df.sort_values("date").reset_index(drop=True)
    X = df[feature_cols].fillna(0).values
    y = df["outbreak_next"].values

    # Chronological 80/20 split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info("Train: %d samples, Test: %d samples, features: %d",
                len(X_train), len(X_test), len(feature_cols))

    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    model_configs = _get_model_configs()
    best_model_name: Optional[str] = None
    best_test_auc: float = -1.0

    for name, config in tqdm(model_configs.items(), desc="Training ML models"):
        try:
            # Hyperparameter search via TimeSeriesSplit CV on training data only
            best_params, cv_scores = _optuna_search(name, config, X_train, y_train, tscv)

            model = _instantiate_model(config["class"], best_params, name)
            _fit_with_early_stopping(model, X_train, y_train, name)
            joblib.dump(model, MODELS_DIR / f"{name}_model.pkl")

            # Evaluate on held-out test set
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            test_metrics = _compute_metrics(y_test, y_pred, y_prob)
            test_metrics["cv_f1_mean"] = float(cv_scores["f1"])
            test_metrics["cv_f1_std"] = float(cv_scores["f1_std"])
            test_metrics["cv_auc_mean"] = float(cv_scores["auc"])
            test_metrics["cv_auc_std"] = float(cv_scores["auc_std"])

            results[name] = {
                "best_params": best_params,
                "cv_scores": cv_scores,
                "test_metrics": test_metrics,
                "feature_cols": feature_cols,
            }

            logger.info("%s — CV F1: %.4f±%.4f, Test Acc: %.4f, Test AUC: %.4f",
                        name, cv_scores["f1"], cv_scores["f1_std"],
                        test_metrics["accuracy"], test_metrics["roc_auc"])

            if test_metrics["roc_auc"] > best_test_auc:
                best_test_auc = test_metrics["roc_auc"]
                best_model_name = name

        except Exception as exc:
            logger.error("%s training failed: %s", name, exc)
            results[name] = {"error": str(exc)}

    # Save best model info
    _save_results(results, best_model_name, best_test_auc)
    return results


def _get_model_configs() -> Dict:
    return {
        "xgboost": {
            "class": XGBClassifier,
            "search_space": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
            },
            "n_trials": 5,
        },
        "lightgbm": {
            "class": LGBMClassifier,
            "search_space": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7, -1],
                "num_leaves": [15, 31],
            },
            "n_trials": 5,
        },
        "catboost": {
            "class": CatBoostClassifier,
            "search_space": {
                "iterations": [100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "depth": [4, 6, 8],
            },
            "n_trials": 5,
        },
    }


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "outbreak_next",
        "confirmed_cases", "suspected_cases", "deaths",
        "outbreak_threshold", "cases_per_100k",
    }
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    return [c for c in numeric_cols if c not in exclude]


def _optuna_search(name: str, config: Dict, X: np.ndarray, y: np.ndarray,
                   tscv: TimeSeriesSplit) -> Tuple[Dict, Dict]:
    """Hyperparameter search using TimeSeriesSplit cross-validation."""
    import optuna

    def objective(trial):
        params = {}
        for key, values in config["search_space"].items():
            if not values:
                continue
            if None in values:
                params[key] = trial.suggest_categorical(key, values)
            elif all(isinstance(v, int) and not isinstance(v, bool) for v in values):
                params[key] = trial.suggest_int(key, min(values), max(values))
            elif all(isinstance(v, float) for v in values):
                params[key] = trial.suggest_float(key, min(values), max(values), log=True)
            else:
                params[key] = trial.suggest_categorical(key, values)

        fold_scores = []
        fold_aucs = []
        for train_idx, val_idx in tscv.split(X):
            if len(np.unique(y[train_idx])) < 2:
                fold_scores.append(0.0)
                fold_aucs.append(0.5)
                continue
            try:
                model = _instantiate_model(config["class"], params, name)
                _fit_with_early_stopping(model, X[train_idx], y[train_idx], name)
                preds = model.predict(X[val_idx])
                probs = model.predict_proba(X[val_idx])[:, 1] if hasattr(model, "predict_proba") else preds
            except Exception:
                fold_scores.append(0.0)
                fold_aucs.append(0.5)
                continue
            fold_scores.append(f1_score(y[val_idx], preds, zero_division=0))
            try:
                fold_aucs.append(roc_auc_score(y[val_idx], probs))
            except ValueError:
                fold_aucs.append(0.5)

        return np.mean(fold_scores)

    study = optuna.create_study(direction="maximize")
    n_trials = config.get("n_trials", 20)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Guard against empty study (all trials failed)
    if not study.trials or len(study.best_params) == 0:
        study.best_params = {}

    # Collect CV scores with the best params
    cv_f1_scores = []
    cv_auc_scores = []
    for train_idx, val_idx in tscv.split(X):
        if len(np.unique(y[train_idx])) < 2:
            cv_f1_scores.append(0.0)
            cv_auc_scores.append(0.5)
            continue
        try:
            model = _instantiate_model(config["class"], study.best_params, name)
            _fit_with_early_stopping(model, X[train_idx], y[train_idx], name)
            preds = model.predict(X[val_idx])
            probs = model.predict_proba(X[val_idx])[:, 1] if hasattr(model, "predict_proba") else preds
        except Exception:
            cv_f1_scores.append(0.0)
            cv_auc_scores.append(0.5)
            continue
        cv_f1_scores.append(f1_score(y[val_idx], preds, zero_division=0))
        try:
            cv_auc_scores.append(roc_auc_score(y[val_idx], probs))
        except ValueError:
            cv_auc_scores.append(0.5)

    cv_scores = {
        "f1": float(np.mean(cv_f1_scores)),
        "f1_std": float(np.std(cv_f1_scores)),
        "auc": float(np.mean(cv_auc_scores)),
        "auc_std": float(np.std(cv_auc_scores)),
        "fold_f1_scores": [float(s) for s in cv_f1_scores],
        "fold_auc_scores": [float(s) for s in cv_auc_scores],
    }

    return study.best_params, cv_scores


def _instantiate_model(cls, params: Dict, name: str):
    """Instantiate a model with appropriate kwargs.

    Handles models that don't support n_jobs or random_state.
    """
    model_kwargs = dict(params)
    no_random_state = {"knn", "naive_bayes", "svm"}
    no_jobs_models = {"decision_tree", "gradient_boosting", "adaboost", "naive_bayes"}
    if name == "catboost":
        model_kwargs["random_state"] = 42
        model_kwargs["verbose"] = 0
    elif name == "xgboost":
        model_kwargs["random_state"] = 42
        model_kwargs["n_jobs"] = -1
        model_kwargs["eval_metric"] = "logloss"
    elif name == "lightgbm":
        model_kwargs["random_state"] = 42
        model_kwargs["n_jobs"] = -1
        model_kwargs["verbose"] = -1
    elif name == "svm":
        model_kwargs["random_state"] = 42
        model_kwargs["probability"] = True
    elif name in no_jobs_models:
        if name not in no_random_state and "random_state" not in model_kwargs:
            model_kwargs["random_state"] = 42
    else:
        if name not in no_random_state:
            model_kwargs["random_state"] = 42
        if name not in no_jobs_models:
            model_kwargs["n_jobs"] = -1
    return cls(**model_kwargs)


def _fit_with_early_stopping(model, X, y, name):
    """Fit model with early stopping where supported."""
    if name == "xgboost":
        model.fit(X, y, eval_set=[(X, y)], verbose=False)
    elif name == "lightgbm":
        try:
            model.fit(X, y, eval_set=[(X, y)], verbose=False)
        except TypeError:
            model.fit(X, y, eval_set=[(X, y)])
    else:
        model.fit(X, y)


def _compute_metrics(y_true, y_pred, y_prob) -> Dict:
    """Compute all classification metrics including calibration."""
    ece = _expected_calibration_error(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "pr_auc": float(average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "brier_score": float(brier_score_loss(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "ece": float(ece),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                                 n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i + 1] + 1e-8)
        if mask.sum() > 0:
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += np.abs(acc - conf) * mask.sum()
    return float(ece / len(y_true))


def _save_results(results: Dict, best_model_name: Optional[str], best_test_auc: float) -> None:
    """Save ML results to JSON and CSV."""
    path = OUTPUTS_DIR / "ml_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("ML results saved to %s", path)

    # Save summary CSV
    summary_rows = []
    for name, data in results.items():
        if "error" in data:
            summary_rows.append({"model": name, "error": data["error"]})
        else:
            tm = data["test_metrics"]
            summary_rows.append({
                "model": name,
                "cv_f1_mean": round(data["cv_scores"]["f1"], 4),
                "cv_f1_std": round(data["cv_scores"]["f1_std"], 4),
                "cv_auc_mean": round(data["cv_scores"]["auc"], 4),
                "cv_auc_std": round(data["cv_scores"]["auc_std"], 4),
                "test_accuracy": round(tm["accuracy"], 4),
                "test_precision": round(tm["precision"], 4),
                "test_recall": round(tm["recall"], 4),
                "test_f1": round(tm["f1"], 4),
                "test_auc": round(tm["roc_auc"], 4),
                "test_pr_auc": round(tm["pr_auc"], 4),
                "test_brier_score": round(tm["brier_score"], 4),
                "test_ece": round(tm["ece"], 4),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUTS_DIR / "ml_results_summary.csv", index=False)

    # Save best model name
    with open(OUTPUTS_DIR / "best_model.txt", "w") as f:
        f.write(best_model_name or "none")
    logger.info("Best model: %s (Test AUC: %.4f)",
                best_model_name, best_test_auc)
