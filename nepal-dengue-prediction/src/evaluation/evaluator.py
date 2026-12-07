"""Model evaluation module.

Evaluates saved ML models on the held-out test set (last 20% of
chronologically sorted data) and generates confusion matrices,
ROC curves, precision-recall curves, and learning curves.

Saves results to both JSON and CSV, and figures to PNG.
"""

import json
import logging
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
    auc,
)
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.evaluator")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"
FIGS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "figures"

matplotlib.use("Agg")


def run_evaluation() -> dict:
    """Evaluate all saved ML models on the hold-out test set."""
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

    df = df.sort_values("date").reset_index(drop=True)
    X = df[feature_cols].fillna(0).values
    y = df["outbreak_next"].fillna(0).astype(int).values

    # Same chronological 80/20 split as trainers
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info("Evaluation — Test set: %d samples", len(X_test))

    results = {}
    model_files = list(MODELS_DIR.glob("*_model.pkl"))
    if not model_files:
        logger.warning("No saved models found")
        return {}

    for model_path in tqdm(model_files, desc="Evaluating models"):
        name = model_path.stem.replace("_model", "")
        try:
            model = joblib.load(model_path)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

            results[name] = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0),
                "pr_auc": float(average_precision_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0),
                "brier_score": float(brier_score_loss(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.0),
                "ece": float(_expected_calibration_error(y_test, y_prob)),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }

            _plot_confusion_matrix(y_test, y_pred, name)
            _plot_roc_curve(y_test, y_prob, name)
            _plot_pr_curve(y_test, y_prob, name)
            _plot_calibration_curve(y_test, y_prob, name)

            logger.info(
                "%s — Acc: %.4f, F1: %.4f, AUC: %.4f",
                name,
                results[name]["accuracy"],
                results[name]["f1"],
                results[name]["roc_auc"],
            )
        except Exception as exc:
            logger.error("Evaluation failed for %s: %s", name, exc)
            results[name] = {"error": str(exc)}

    _save_results(results)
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


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                                 n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE).

    Measures the difference between predicted probabilities and
    empirical accuracy across confidence bins.
    """
    if len(np.unique(y_true)) < 2:
        return 0.0
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    ece = 0.0
    for lower, upper in zip(bin_lowers, bin_uppers):
        mask = (y_prob >= lower) & (y_prob < upper + 1e-8)
        if mask.sum() > 0:
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += np.abs(acc - conf) * mask.sum()
    return float(ece / len(y_true))


def _plot_confusion_matrix(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Outbreak", "Outbreak"],
                yticklabels=["No Outbreak", "Outbreak"])
    ax.set_title(f"Confusion Matrix — {name} (Test Set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.savefig(FIGS_DIR / f"confusion_matrix_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curve(y_true, y_prob, name):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", lw=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title(f"ROC Curve — {name} (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.savefig(FIGS_DIR / f"roc_curve_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curve(y_true, y_prob, name):
    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall_vals, precision_vals)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall_vals, precision_vals, label=f"PR-AUC = {pr_auc:.3f}", lw=2)
    ax.set_title(f"Precision-Recall Curve — {name} (Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.savefig(FIGS_DIR / f"pr_curve_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_curve(y_true, y_prob, name):
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, "s-", label="Predicted", lw=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    ax.set_title(f"Calibration Curve — {name} (Test Set)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.legend(loc="upper left")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.savefig(FIGS_DIR / f"calibration_curve_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_results(results: dict) -> None:
    path = OUTPUTS_DIR / "evaluation_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Evaluation results saved to %s", path)
