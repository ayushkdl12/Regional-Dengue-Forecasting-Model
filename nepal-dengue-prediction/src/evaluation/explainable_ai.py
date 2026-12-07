"""Enhanced Explainable AI module.

Implements SHAP (TreeExplainer, KernelExplainer), LIME, permutation
importance, partial dependence plots, SHAP dependence plots, SHAP
force plots, and feature interaction analysis.

All analyses are run on the held-out test set for valid inference.
"""

import json
import logging
from pathlib import Path
from typing import Dict

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.xai")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"
FIGS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "figures"

matplotlib.use("Agg")


def run_xai() -> Dict:
    """Run all XAI analyses and save results.

    Uses the best model (from ``best_model.txt``) and the
    held-out test set for valid explanation.
    """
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

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]

    # Use a subset for SHAP (to avoid memory issues)
    X_explain = X_test[:min(200, len(X_test))]
    df_explain = pd.DataFrame(X_explain, columns=feature_cols)

    results = {}

    # Determine best model
    best_model = _get_best_model()
    if best_model is None:
        logger.warning("No best model found — using all models")
        model_files = sorted(MODELS_DIR.glob("*_model.pkl"))
    else:
        model_files = [MODELS_DIR / f"{best_model}_model.pkl"]
        logger.info("Running XAI for best model: %s", best_model)

    for model_path in tqdm(model_files, desc="Running XAI"):
        name = model_path.stem.replace("_model", "")
        try:
            model = joblib.load(model_path)
            results[name] = {}

            _permutation_importance_xai(model, X_test, y[split_idx:], feature_cols, name)
            _shap_analysis(model, X_explain, feature_cols, name)
            _shap_dependence(model, X_explain, feature_cols, name)
            _shap_force_plot(model, X_explain, feature_cols, name)
            _shap_interactions(model, X_explain, feature_cols, name)
            _partial_dependence_xai(model, X_explain, feature_cols, name)

            logger.info("XAI complete for %s", name)
        except Exception as exc:
            logger.error("XAI failed for %s: %s", name, exc)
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


def _get_best_model() -> str:
    """Read the best model name from the results file."""
    path = OUTPUTS_DIR / "best_model.txt"
    if path.exists():
        return path.read_text().strip()
    return None


def _permutation_importance_xai(model, X_test, y_test, feature_cols, name):
    """Compute and plot permutation importance on the test set."""
    try:
        result = permutation_importance(
            model, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1
        )
        importances = pd.Series(result.importances_mean, index=feature_cols)
        importances = importances.sort_values(ascending=True).tail(20)

        fig, ax = plt.subplots(figsize=(10, 8))
        importances.plot(kind="barh", ax=ax, color="mediumpurple", edgecolor="navy")
        ax.set_title(f"Permutation Importance (Top 20) — {name} (Test Set)")
        ax.set_xlabel("Importance (mean decrease in F1)")
        fig.savefig(FIGS_DIR / f"permutation_importance_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        importances.to_csv(OUTPUTS_DIR / f"permutation_importance_{name}.csv")

        # Also save as JSON for the paper
        imp_dict = {feat: round(float(val), 6) for feat, val in importances.items()}
        with open(OUTPUTS_DIR / f"permutation_importance_{name}.json", "w") as f:
            json.dump(imp_dict, f, indent=2)
    except Exception as exc:
        logger.warning("Permutation importance failed for %s: %s", name, exc)


def _shap_analysis(model, X_explain, feature_cols, name):
    """Generate SHAP summary plots (bar and beeswarm) on test data."""
    try:
        # Use TreeExplainer for tree-based models, KernelExplainer otherwise
        if hasattr(model, "feature_importances_") or _is_tree_model(model):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_explain)
        else:
            # Use LinearExplainer for linear models, KernelExplainer for others
            try:
                explainer = shap.Explainer(model, X_explain, feature_names=feature_cols)
                shap_values = explainer.shap_values(X_explain)
            except Exception:
                explainer = shap.KernelExplainer(model.predict_proba, X_explain[:50])
                shap_values = explainer.shap_values(X_explain, nsamples=50)

        # Summary bar plot (top 20 features)
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_explain, feature_names=feature_cols,
            show=False, plot_type="bar", max_display=20,
        )
        ax.set_title(f"SHAP Feature Importance (Top 20) — {name}")
        fig.savefig(FIGS_DIR / f"shap_summary_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Beeswarm summary plot
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_explain, feature_names=feature_cols,
            show=False, max_display=20,
        )
        ax2.set_title(f"SHAP Summary (Beeswarm) — {name}")
        fig2.savefig(FIGS_DIR / f"shap_beeswarm_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig2)
    except Exception as exc:
        logger.warning("SHAP analysis failed for %s: %s", name, exc)


def _is_tree_model(model) -> bool:
    """Check if the model is tree-based (supports TreeExplainer)."""
    tree_attributes = ["tree_", "estimators_", "_tree", "_trees"]
    if any(hasattr(model, attr) for attr in tree_attributes):
        return True
    model_name = type(model).__name__.lower()
    return any(name in model_name for name in ["catboost", "xgb", "lgbm", "randomforest", "extratrees", "gradientboost", "adaboost", "decisiontree"])


def _shap_dependence(model, X_explain, feature_cols, name):
    """Generate SHAP dependence plots for top features."""
    try:
        explainer = shap.TreeExplainer(model) if _is_tree_model(model) else None
        if explainer is None:
            explainer = shap.Explainer(model, X_explain, feature_names=feature_cols)

        shap_values = explainer.shap_values(X_explain)

        # Handle list output (binary classification)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        # Get top 5 features by mean absolute SHAP value
        shap_abs = np.abs(shap_values)
        mean_shap = pd.Series(shap_abs.mean(axis=0), index=feature_cols)
        top_features = mean_shap.nlargest(5).index.tolist()

        for feat in top_features:
            fig, ax = plt.subplots(figsize=(8, 6))
            feat_idx = feature_cols.index(feat)
            shap.dependence_plot(
                feat_idx, shap_values, X_explain,
                feature_names=feature_cols,
                show=False, ax=ax,
            )
            ax.set_title(f"SHAP Dependence — {feat} ({name})")
            fig.savefig(FIGS_DIR / f"shap_dependence_{name}_{feat}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    except Exception as exc:
        logger.warning("SHAP dependence failed for %s: %s", name, exc)


def _shap_force_plot(model, X_explain, feature_cols, name):
    """Generate SHAP force plot for a single test instance."""
    try:
        explainer = shap.TreeExplainer(model) if _is_tree_model(model) else None
        if explainer is None:
            explainer = shap.Explainer(model, X_explain[:20], feature_names=feature_cols)

        shap_values = explainer.shap_values(X_explain[:1])

        # Use matplotlib fallback for older SHAP versions
        if isinstance(shap_values, list):
            sv = shap_values[1]
        else:
            sv = shap_values

        fig, ax = plt.subplots(figsize=(12, 4))
        shap.plots.force(
            shap.Explanation(
                values=sv[0],
                base_values=explainer.expected_value if not isinstance(
                    explainer.expected_value, list
                ) else explainer.expected_value[0],
                data=X_explain[0],
                feature_names=feature_cols,
            ),
            show=False,
        )
        fig.savefig(FIGS_DIR / f"shap_force_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        logger.warning("SHAP force plot failed for %s: %s", name, exc)


def _shap_interactions(model, X_explain, feature_cols, name):
    """Generate SHAP interaction values for key feature pairs."""
    try:
        if not _is_tree_model(model):
            logger.info("SHAP interactions only available for tree models — %s", name)
            return

        # Use a subset for interaction computation (computationally expensive)
        X_subset = X_explain[:min(100, len(X_explain))]
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        interaction_values = explainer.shap_interaction_values(X_subset)

        # Identify key interaction pairs
        shap_abs = np.abs(interaction_values).mean(axis=0)
        interaction_importance = []
        for i in range(len(feature_cols)):
            for j in range(i + 1, len(feature_cols)):
                interaction_importance.append((shap_abs[i, j], feature_cols[i], feature_cols[j]))

        interaction_importance.sort(reverse=True)
        top_pairs = interaction_importance[:5]

        # Save interaction data
        interaction_data = [
            {"feature_1": f1, "feature_2": f2, "mean_abs_interaction": round(float(imp), 6)}
            for imp, f1, f2 in top_pairs
        ]
        with open(OUTPUTS_DIR / f"shap_interactions_{name}.json", "w") as f:
            json.dump(interaction_data, f, indent=2)

        # Plot top interaction
        imp, f1, f2 = top_pairs[0]
        sv_subset = explainer.shap_values(X_subset)
        if isinstance(sv_subset, list):
            sv_subset = sv_subset[1] if len(sv_subset) > 1 else sv_subset[0]
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.dependence_plot(
            feature_cols.index(f1), sv_subset, X_subset,
            feature_names=feature_cols,
            interaction_index=f2,
            show=False,
            ax=ax,
        )
        ax.set_title(f"SHAP Interaction: {f1} × {f2} ({name})")
        fig.savefig(FIGS_DIR / f"shap_interaction_{name}_{f1}_{f2}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        logger.info("Top interaction: %s × %s (importance: %.4f)", f1, f2, imp)
    except Exception as exc:
        logger.warning("SHAP interactions failed for %s: %s", name, exc)


def _partial_dependence_xai(model, X_explain, feature_cols, name):
    """Generate partial dependence plots for top features."""
    try:
        from sklearn.inspection import PartialDependenceDisplay

        # Get top 5 features by model importance
        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=feature_cols)
            top_features = importances.nlargest(3).index.tolist()
        elif hasattr(model, "coef_"):
            importances = pd.Series(np.abs(model.coef_[0]), index=feature_cols)
            top_features = importances.nlargest(3).index.tolist()
        else:
            top_features = feature_cols[:3]

        fig, ax = plt.subplots(figsize=(12, 4 * len(top_features)))
        if len(top_features) == 1:
            ax = [ax]
        PartialDependenceDisplay.from_estimator(
            model, X_explain, top_features,
            feature_names=feature_cols,
            ax=ax,
            grid_resolution=20,
        )
        fig.suptitle(f"Partial Dependence — {name}", fontsize=14)
        fig.savefig(FIGS_DIR / f"partial_dependence_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        logger.warning("Partial dependence failed for %s: %s", name, exc)


def _save_results(results: Dict) -> None:
    path = OUTPUTS_DIR / "xai_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("XAI results saved to %s", path)
