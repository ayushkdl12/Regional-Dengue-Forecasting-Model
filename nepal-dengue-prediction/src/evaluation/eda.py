"""Exploratory Data Analysis module.

Generates publication-quality visualizations for the
Nepal Dengue Prediction dataset and saves them as PNG.
"""

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm

logger = logging.getLogger("dengue-prediction.eda")

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
FIGS_DIR = Path(__file__).resolve().parent.parent.parent / "reports" / "figures"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"

matplotlib.use("Agg")
plt.style.use("seaborn-v0_8-whitegrid")


def run_eda() -> None:
    """Run full EDA pipeline and save all figures."""
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PROCESSED_DIR / "feature_engineered_data.csv")
    if df.empty:
        logger.warning("No feature-engineered data found")
        return

    logger.info("Running EDA on %d rows", len(df))

    _summary_stats(df)
    _correlation_matrix(df)
    _missing_heatmap(df)
    _province_outbreak_map(df)
    _province_comparison(df)
    _yearly_trend(df)
    _monthly_trend(df)
    _box_plots(df)
    _histograms(df)
    _time_series_plots(df)
    _feature_importance_chart(df)

    logger.info("EDA complete — figures saved to %s", FIGS_DIR)


def _summary_stats(df):
    desc = df.describe()
    desc.to_csv(OUTPUTS_DIR / "summary_statistics.csv")
    logger.info("Summary statistics saved")


def _correlation_matrix(df):
    numeric = df.select_dtypes(include=["float64", "int64"])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(corr, cmap="RdYlBu_r", center=0, ax=ax, rasterized=True)
    ax.set_title("Correlation Matrix")
    fig.savefig(FIGS_DIR / "correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _missing_heatmap(df):
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        missing.plot(kind="barh", ax=ax, color="coral")
        ax.set_title("Missing Values per Column")
        fig.savefig(FIGS_DIR / "missing_values.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _province_outbreak_map(df):
    province_outbreak = (
        df.groupby("province")["outbreak_next"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    province_outbreak.plot(kind="barh", ax=ax, color="crimson", edgecolor="darkred")
    ax.set_title("Province-wise Outbreak Rate (t+1 Prediction)")
    ax.set_xlabel("Outbreak Rate")
    ax.set_ylabel("")
    fig.savefig(FIGS_DIR / "province_outbreak_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _province_comparison(df):
    province_stats = (
        df.groupby("province")["confirmed_cases"]
        .agg(["mean", "median", "std", "sum"])
        .round(2)
    )
    province_stats.to_csv(OUTPUTS_DIR / "province_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    province_stats["mean"].sort_values().plot(kind="barh", ax=axes[0], color="teal")
    axes[0].set_title("Mean Cases by Province")
    province_stats["sum"].sort_values().plot(kind="barh", ax=axes[1], color="orange")
    axes[1].set_title("Total Cases by Province")
    province_stats["std"].sort_values().plot(kind="barh", ax=axes[2], color="purple")
    axes[2].set_title("Std Dev by Province")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "province_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _yearly_trend(df):
    yearly = df.groupby("year")["confirmed_cases"].sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    yearly.plot(ax=ax, marker="o", color="darkred")
    ax.set_title("Year-wise Dengue Cases Trend")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Cases")
    fig.savefig(FIGS_DIR / "yearly_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _monthly_trend(df):
    monthly = df.groupby("month")["confirmed_cases"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    monthly.plot(ax=ax, marker="s", color="steelblue")
    ax.set_title("Average Monthly Cases")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Cases")
    fig.savefig(FIGS_DIR / "monthly_trend.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _box_plots(df):
    numeric_cols = ["avg_temp", "rainfall", "humidity", "confirmed_cases"]
    available = [c for c in numeric_cols if c in df.columns]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 5))
        if len(available) == 1:
            axes = [axes]
        for ax, col in zip(axes, available):
            df.boxplot(column=col, ax=ax)
            ax.set_title(col)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "box_plots.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _histograms(df):
    numeric_cols = ["confirmed_cases", "avg_temp", "rainfall", "humidity"]
    available = [c for c in numeric_cols if c in df.columns]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
        if len(available) == 1:
            axes = [axes]
        for ax, col in zip(axes, available):
            df[col].hist(bins=30, ax=ax, color="steelblue", edgecolor="white")
            ax.set_title(col)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "histograms.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _time_series_plots(df):
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        ts = df.groupby("date")["confirmed_cases"].sum()
        fig, ax = plt.subplots(figsize=(14, 5))
        ts.plot(ax=ax, color="darkorange")
        ax.set_title("Time Series of Total Dengue Cases")
        fig.savefig(FIGS_DIR / "time_series.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def _feature_importance_chart(df):
    from sklearn.ensemble import RandomForestClassifier

    feature_cols = _get_feature_cols(df)
    if not feature_cols:
        return
    X = df[feature_cols].fillna(0).values
    y = df["outbreak"].values
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(10, 8))
    importances.plot(kind="barh", ax=ax, color="forestgreen")
    ax.set_title("Top 20 Feature Importances (Random Forest)")
    fig.savefig(FIGS_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {
        "year", "month", "date", "district", "province",
        "month_name", "season", "outbreak", "outbreak_next",
        "confirmed_cases", "suspected_cases", "deaths",
        "outbreak_threshold", "cases_per_100k",
    }
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    return [c for c in numeric_cols if c not in exclude]