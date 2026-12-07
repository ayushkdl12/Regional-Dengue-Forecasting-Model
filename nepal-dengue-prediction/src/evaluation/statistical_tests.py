"""Statistical testing module for model comparison.

Implements:
  * McNemar's test for comparing paired classification predictions.
  * DeLong's test for comparing ROC-AUC of two models.
  * Bootstrap confidence intervals for performance metrics.

All tests are executed on the held-out test set to ensure
valid statistical inference (no look-ahead bias).
"""

import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, average_precision_score,
)
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.stats")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"


def run_statistical_tests() -> Dict:
    """Run all pairwise statistical tests between saved ML models."""
    logger.info("Running statistical tests")

    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    if df.empty:
        logger.warning("No feature-engineered data found")
        return {}

    feature_cols = _get_feature_cols(df)
    df = df.sort_values("date").reset_index(drop=True)
    X = df[feature_cols].fillna(0).values
    y = df["outbreak_next"].fillna(0).astype(int).values

    split_idx = int(len(X) * 0.8)
    X_test, y_test = X[split_idx:], y[split_idx:]

    # Load all models and collect test-set predictions
    model_preds: Dict[str, Dict] = {}
    model_files = sorted(MODELS_DIR.glob("*_model.pkl"))
    for mf in tqdm(model_files, desc="Loading models for stats"):
        name = mf.stem.replace("_model", "")
        try:
            import joblib
            model = joblib.load(mf)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                probs = model.decision_function(X_test)
            else:
                probs = model.predict(X_test)
            preds = (probs > 0.5).astype(int)
            model_preds[name] = {"probs": probs, "preds": preds}
        except Exception as exc:
            logger.warning("Failed to load %s: %s", name, exc)

    if len(model_preds) < 2:
        logger.warning("Need at least 2 models for comparison")
        return {}

    results = {}

    # 1. McNemar's test — pairwise comparison of predictions
    results["mcnemar"] = _run_mcnemar_tests(model_preds, y_test)

    # 2. DeLong's test — pairwise comparison of AUCs
    results["delong"] = _run_delong_tests(model_preds, y_test)

    # 3. Bootstrap CIs for the best model
    results["bootstrap_cis"] = _run_bootstrap_cis(model_preds, y_test)

    path = OUTPUTS_DIR / "statistical_tests.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Statistical test results saved to %s", path)
    return results


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "outbreak_next",
        "confirmed_cases", "suspected_cases", "deaths",
        "outbreak_threshold", "cases_per_100k",
    }
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    return [c for c in numeric_cols if c not in exclude]


def _mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray,
                   pred_b: np.ndarray) -> Dict:
    """McNemar's test for two classifiers on the same test set.

    Returns the contingency table counts and the test result.
    """
    b01 = int(np.sum((pred_a != pred_b) & (pred_b == 1) & (pred_a == 0)))
    b10 = int(np.sum((pred_a != pred_b) & (pred_b == 0) & (pred_a == 1)))
    table = np.array([[0, b01], [b10, 0]])
    # Use exact binomial test when n is small
    n = b01 + b10
    if n == 0:
        p_value = 1.0
        statistic = 0.0
    elif n < 25:
        # Exact binomial test
        statistic = 0.0
        p_value = 2 * stats.binomtest(min(b01, b10), n).pvalue
    else:
        # Chi-squared approximation with continuity correction
        statistic = (abs(b01 - b10) - 1) ** 2 / n
        p_value = 1 - stats.chi2.cdf(statistic, df=1)

    return {
        "b01": b01,
        "b10": b10,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
    }


def _run_mcnemar_tests(model_preds: Dict, y_test: np.ndarray) -> List[Dict]:
    """Run McNemar's test for all pairs of models."""
    results = []
    model_names = sorted(model_preds.keys())
    for model_a, model_b in combinations(model_names, 2):
        result = _mcnemar_test(y_test, model_preds[model_a]["preds"],
                                model_preds[model_b]["preds"])
        result["model_a"] = model_a
        result["model_b"] = model_b
        results.append(result)
        logger.info("McNemar(%s, %s): p=%.4f, significant=%s",
                     model_a, model_b, result["p_value"], result["significant"])
    return results


def _delong_roc_variance(ground_truth: np.ndarray,
                          predictions: np.ndarray) -> Tuple[float, float]:
    """Compute AUC and its variance using DeLong's structural component method.
    
    Reference: DeLong et al. (1988), "Comparing the Areas Under Two
    or More Correlated Receiver Operating Characteristic Curves".
    """
    pos_mask = ground_truth == 1
    neg_mask = ground_truth == 0
    
    pos_scores = predictions[pos_mask]
    neg_scores = predictions[neg_mask]
    
    m = len(neg_scores)  # number of negatives
    n = len(pos_scores)  # number of positives
    
    if m == 0 or n == 0:
        return 0.5, 0.0
    
    # Compute AUC using the Mann-Whitney U statistic
    auc = np.sum(pos_scores[:, None] > neg_scores[None, :]) / (m * n)
    
    # Structural component V_10 (for each positive case)
    V_10 = np.array([np.sum(pos > neg_scores) / m for pos in pos_scores])
    # Structural component V_01 (for each negative case)
    V_01 = np.array([np.sum(neg < pos_scores) / n for neg in neg_scores])
    
    # DeLong variance formula
    var = (np.var(V_10, ddof=1) / n + np.var(V_01, ddof=1) / m) / (n + m)
    
    return float(auc), float(var)


def _delong_covariance(ground_truth: np.ndarray,
                       probs_a: np.ndarray, probs_b: np.ndarray) -> float:
    """Compute covariance of AUCs for two models using DeLong's method."""
    pos_mask = ground_truth == 1
    neg_mask = ground_truth == 0
    
    pos_a = probs_a[pos_mask]
    neg_a = probs_a[neg_mask]
    pos_b = probs_b[pos_mask]
    neg_b = probs_b[neg_mask]
    
    m = len(neg_a)
    n = len(pos_a)
    
    if m == 0 or n == 0:
        return 0.0
    
    # Structural components for both models
    V_10_a = np.array([np.sum(pos > neg_a) / m for pos in pos_a])
    V_01_a = np.array([np.sum(neg < pos_a) / n for neg in neg_a])
    V_10_b = np.array([np.sum(pos > neg_b) / m for pos in pos_b])
    V_01_b = np.array([np.sum(neg < pos_b) / n for neg in neg_b])
    
    # Covariance of structural components
    cov_10 = np.cov(V_10_a, V_10_b, ddof=1)[0, 1] / n if n > 1 else 0
    cov_01 = np.cov(V_01_a, V_01_b, ddof=1)[0, 1] / m if m > 1 else 0
    
    return (cov_10 + cov_01) / (n + m)


def _run_delong_tests(model_preds: Dict, y_test: np.ndarray) -> List[Dict]:
    """Run DeLong's test for comparing two AUCs on the same test set."""
    results = []
    model_names = sorted(model_preds.keys())

    for model_a, model_b in combinations(model_names, 2):
        probs_a = model_preds[model_a]["probs"]
        probs_b = model_preds[model_b]["probs"]

        auc_a, var_a = _delong_roc_variance(y_test, probs_a)
        auc_b, var_b = _delong_roc_variance(y_test, probs_b)
        cov_ab = _delong_covariance(y_test, probs_a, probs_b)

        diff = auc_a - auc_b
        se = np.sqrt(var_a + var_b - 2 * cov_ab)
        if se > 0:
            z = diff / se
            p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        else:
            z = 0.0
            p_value = 1.0

        results.append({
            "model_a": model_a,
            "model_b": model_b,
            "auc_a": round(float(auc_a), 4),
            "auc_b": round(float(auc_b), 4),
            "auc_diff": round(float(diff), 4),
            "z_statistic": round(float(z), 4),
            "p_value": round(float(p_value), 4),
            "significant": bool(p_value < 0.05),
        })
        logger.info("DeLong(%s, %s): AUC %.3f vs %.3f, p=%.4f",
                     model_a, model_b, auc_a, auc_b, p_value)

    return results


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  y_prob: np.ndarray, n_bootstrap: int = 1000,
                  alpha: float = 0.05) -> Dict:
    """Compute bootstrap confidence intervals for metrics."""
    rng = np.random.default_rng(42)
    n = len(y_true)
    metrics = {"accuracy": [], "f1": [], "roc_auc": [], "precision": [], "recall": []}

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        p_b = y_pred[idx]
        prob_b = y_prob[idx]
        if len(np.unique(y_b)) < 2:
            continue
        metrics["accuracy"].append(accuracy_score(y_b, p_b))
        metrics["f1"].append(f1_score(y_b, p_b, zero_division=0))
        metrics["roc_auc"].append(roc_auc_score(y_b, prob_b))
        metrics["precision"].append(precision_score(y_b, p_b, zero_division=0))
        metrics["recall"].append(recall_score(y_b, p_b, zero_division=0))

    cis = {}
    for metric, vals in metrics.items():
        vals = np.array(vals)
        lower = float(np.percentile(vals, 100 * alpha / 2))
        upper = float(np.percentile(vals, 100 * (1 - alpha / 2)))
        cis[metric] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "ci_lower": round(lower, 4),
            "ci_upper": round(upper, 4),
        }
    return cis


def _run_bootstrap_cis(model_preds: Dict, y_test: np.ndarray) -> Dict:
    """Run bootstrap CIs for each model."""
    results = {}
    for name, preds_data in model_preds.items():
        results[name] = _bootstrap_ci(
            y_test, preds_data["preds"], preds_data["probs"]
        )
        logger.info("Bootstrap CI for %s: AUC %.3f [%.3f, %.3f]",
                     name, results[name]["roc_auc"]["mean"],
                     results[name]["roc_auc"]["ci_lower"],
                     results[name]["roc_auc"]["ci_upper"])
    return results


if __name__ == "__main__":
    run_statistical_tests()
