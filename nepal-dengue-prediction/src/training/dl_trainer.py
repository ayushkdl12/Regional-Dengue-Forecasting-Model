"""Deep learning model training module with time-series cross-validation.

Trains LSTM, Bi-LSTM, GRU, CNN-LSTM, and Transformer models
for dengue outbreak prediction.  Uses expanding-window
TimeSeriesSplit (5 folds) for cross-validation and a chronological
hold-out test set for final evaluation.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from tensorflow import keras
from tensorflow.keras import layers
from tqdm import tqdm

# Use CPU only
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logger = logging.getLogger("dengue-prediction.dl")

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent.parent / "outputs"

SEQ_LENGTH = 6
BATCH_SIZE = 16
EPOCHS = 50
N_SPLITS = 5


def train_all_dl_models() -> Dict[str, Dict]:
    """Train all DL models with TimeSeriesSplit CV and return results."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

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

    # Chronological 80/20 split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_train_scaled = X_scaled[:split_idx]
    X_test_scaled = X_scaled[split_idx:]
    joblib.dump(scaler, MODELS_DIR / "dl_scaler.pkl")

    X_train_seq, y_train_seq = _to_sequences(X_train_scaled, y_train, SEQ_LENGTH)
    X_test_seq, y_test_seq = _to_sequences(X_test_scaled, y_test, SEQ_LENGTH)

    if X_train_seq is None or X_test_seq is None:
        logger.warning("Not enough data for sequences")
        return {}

    logger.info("DL Train: %d sequences, Test: %d sequences",
                len(X_train_seq), len(X_test_seq))

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    model_configs = {
        "lstm": _build_lstm,
        "bi_lstm": _build_bi_lstm,
        "gru": _build_gru,
        "cnn_lstm": _build_cnn_lstm,
        "transformer": _build_transformer,
    }

    results = {}
    for name, builder in tqdm(model_configs.items(), desc="Training DL models"):
        try:
            input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])

            # CV scores
            cv_f1_scores = []
            cv_auc_scores = []
            for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train_seq)):
                keras.backend.clear_session()
                model = builder(input_shape)
                model.compile(
                    optimizer="adam",
                    loss="binary_crossentropy",
                    metrics=["accuracy"],
                )
                model.fit(
                    X_train_seq[train_idx], y_train_seq[train_idx],
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(X_train_seq[val_idx], y_train_seq[val_idx]),
                    verbose=0,
                )
                val_probs = model.predict(X_train_seq[val_idx], verbose=0).flatten()
                val_preds = (val_probs > 0.5).astype(int)
                cv_f1_scores.append(f1_score(y_train_seq[val_idx], val_preds, zero_division=0))
                try:
                    cv_auc_scores.append(roc_auc_score(y_train_seq[val_idx], val_probs))
                except ValueError:
                    cv_auc_scores.append(0.5)

            # Final model on full train, evaluate on test
            keras.backend.clear_session()
            model = builder(input_shape)
            model.compile(
                optimizer="adam",
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )
            model.fit(
                X_train_seq, y_train_seq,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                validation_split=0.2,
                verbose=0,
            )

            test_probs = model.predict(X_test_seq, verbose=0).flatten()
            test_preds = (test_probs > 0.5).astype(int)

            test_metrics = _compute_metrics(y_test_seq, test_preds, test_probs)
            test_metrics["cv_f1_mean"] = float(np.mean(cv_f1_scores))
            test_metrics["cv_f1_std"] = float(np.std(cv_f1_scores))
            test_metrics["cv_auc_mean"] = float(np.mean(cv_auc_scores))
            test_metrics["cv_auc_std"] = float(np.std(cv_auc_scores))

            # Monte Carlo Dropout uncertainty estimation
            mc_mean, mc_std = _mc_dropout_uncertainty(model, X_test_seq, input_shape, builder)
            test_metrics["mc_dropout_mean"] = mc_mean
            test_metrics["mc_dropout_std"] = mc_std

            model.save(MODELS_DIR / f"{name}_model.keras")
            results[name] = {
                "test_metrics": test_metrics,
                "cv_f1_mean": float(np.mean(cv_f1_scores)),
                "cv_auc_mean": float(np.mean(cv_auc_scores)),
            }
            logger.info("%s — CV F1: %.4f±%.4f, Test Acc: %.4f, Test AUC: %.4f",
                        name, np.mean(cv_f1_scores), np.std(cv_f1_scores),
                        test_metrics["accuracy"], test_metrics["roc_auc"])

        except Exception as exc:
            logger.error("%s training failed: %s", name, exc)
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


def _to_sequences(X, y, seq_length=SEQ_LENGTH):
    """Create sequences for time-series deep learning."""
    if len(X) < seq_length + 1:
        logger.warning("Not enough data for sequences")
        return None, None
    X_seq, y_seq = [], []
    for i in range(seq_length, len(X)):
        X_seq.append(X[i - seq_length: i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def _build_lstm(input_shape):
    model = keras.Sequential([
        layers.LSTM(64, input_shape=input_shape, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(32),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def _build_bi_lstm(input_shape):
    model = keras.Sequential([
        layers.Bidirectional(
            layers.LSTM(32, return_sequences=True),
            input_shape=input_shape,
        ),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.LSTM(16)),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def _build_gru(input_shape):
    model = keras.Sequential([
        layers.GRU(64, input_shape=input_shape, return_sequences=True),
        layers.Dropout(0.3),
        layers.GRU(32),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def _build_cnn_lstm(input_shape):
    model = keras.Sequential([
        layers.Conv1D(64, 2, activation="relu", padding="same", input_shape=input_shape),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 2, activation="relu", padding="same"),
        layers.LSTM(32),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def _build_transformer(input_shape):
    inputs = keras.Input(shape=input_shape)
    x = layers.MultiHeadAttention(
        num_heads=4, key_dim=input_shape[-1]
    )(inputs, inputs)
    x = layers.LayerNormalization(epsilon=1e-6)(x + inputs)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model


def _compute_metrics(y_true, y_pred, y_prob) -> Dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "pr_auc": float(average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "brier_score": float(brier_score_loss(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _mc_dropout_uncertainty(model, X_seq, input_shape, builder, n_samples=30):
    """Estimate predictive uncertainty via Monte Carlo Dropout.

    Runs the model 30 times with dropout enabled, returning the
    mean prediction and standard deviation across samples.
    """
    import tensorflow as tf
    from tensorflow.keras import backend as K

    try:
        # Create a new model with dropout always on
        mc_model = builder(input_shape)
        # Copy weights from trained model
        mc_model.set_weights(model.get_weights())
        # Enable training mode to keep dropout active
        mc_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

        preds = []
        for _ in range(n_samples):
            pred = mc_model.predict(X_seq, verbose=0, training=True).flatten()
            preds.append(pred)
        preds = np.array(preds)
        mean_pred = float(np.mean(preds))
        std_pred = float(np.std(preds))
        del mc_model
        K.clear_session()
        return mean_pred, std_pred
    except Exception:
        K.clear_session()
        return 0.0, 0.0


def _save_results(results: Dict) -> None:
    path = OUTPUTS_DIR / "dl_results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("DL results saved to %s", path)

    # Save summary CSV
    summary_rows = []
    for name, data in results.items():
        if "error" in data:
            summary_rows.append({"model": name, "error": data["error"]})
        else:
            tm = data["test_metrics"]
            summary_rows.append({
                "model": name,
                "cv_f1_mean": round(data["cv_f1_mean"], 4),
                "cv_auc_mean": round(data["cv_auc_mean"], 4),
                "test_accuracy": round(tm["accuracy"], 4),
                "test_precision": round(tm["precision"], 4),
                "test_recall": round(tm["recall"], 4),
                "test_f1": round(tm["f1"], 4),
                "test_auc": round(tm["roc_auc"], 4),
                "test_pr_auc": round(tm["pr_auc"], 4),
            })
    pd.DataFrame(summary_rows).to_csv(OUTPUTS_DIR / "dl_results_summary.csv", index=False)
