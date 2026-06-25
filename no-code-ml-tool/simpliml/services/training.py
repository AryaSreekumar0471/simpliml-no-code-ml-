"""Model construction, cross-validated metrics and single-row inference.

Two clean-ups versus the original:

1. ``cross_validate`` is called once with all four scorers instead of calling
   ``cross_val_score`` four separate times (which refit the model 4x).
2. The model factory lives in one place instead of being duplicated across the
   training and experiment routes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import normalize_names

# Friendly model name -> spelled-out label used in reports / filenames.
MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "knn": "KNN",
    "logistic": "Logistic Regression",
    "logistic_regression": "Logistic Regression",
}


def make_model(model_name: str):
    """Return a fresh, unfitted estimator for the given model name."""
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=42)
    if model_name == "knn":
        return KNeighborsClassifier(n_neighbors=5)
    if model_name in ("logistic", "logistic_regression"):
        return LogisticRegression(max_iter=1000, solver="lbfgs")
    raise ValueError(f"Unknown model: {model_name}")


def cross_validated_metrics(estimator, X, y, cv_folds: int) -> dict[str, str]:
    """Return accuracy/precision/recall/f1 (formatted to 2 dp) via CV."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, average="macro", zero_division=0),
        "recall": make_scorer(recall_score, average="macro", zero_division=0),
        "f1": make_scorer(f1_score, average="macro", zero_division=0),
    }
    scores = cross_validate(estimator, X, y, cv=cv, scoring=scoring)
    return {
        "accuracy": f"{np.mean(scores['test_accuracy']):.2f}",
        "accuracy_std": f"{np.std(scores['test_accuracy']):.2f}",
        "precision": f"{np.mean(scores['test_precision']):.2f}",
        "recall": f"{np.mean(scores['test_recall']):.2f}",
        "f1": f"{np.mean(scores['test_f1']):.2f}",
    }


def payload_to_model_row(
    payload: dict[str, Any],
    *,
    steps: list[str],
    encode_method: str,
    onehot_categories: dict[str, list[str]],
    label_mapping: dict[str, dict[str, int]],
    scale_params: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transform one raw input record into the model's feature space.

    Mirrors the preprocessing applied at training time (clean names, encode,
    scale) and aligns the result to the trained feature order.
    """
    row = pd.DataFrame([payload])

    if "clean" in steps:
        row.columns = normalize_names(row.columns)

    for col in row.columns:
        if col in label_mapping or col in onehot_categories:
            row[col] = row[col].astype(str)
        else:
            row[col] = pd.to_numeric(row[col], errors="coerce")

    enc_df = _encode_row(row, steps, encode_method, onehot_categories, label_mapping)
    _scale_row_inplace(enc_df, scale_params)

    return enc_df.reindex(columns=feature_columns, fill_value=0)


def _encode_row(row, steps, encode_method, onehot_categories, label_mapping):
    if "encode" not in steps:
        return row

    if encode_method == "label":
        for col, mapping in label_mapping.items():
            if col in row.columns:
                value = str(row.at[0, col])
                row.at[0, col] = mapping.get(value, np.nan)
        return row

    enc_df = row.copy()
    for col, cats in onehot_categories.items():
        for cat in cats:
            enc_df[f"{col}_{cat}"] = 1 if str(row.get(col, "")) == str(cat) else 0
        if col in enc_df.columns:
            enc_df.drop(columns=[col], inplace=True)
    return enc_df


def _scale_row_inplace(enc_df, scale_params) -> None:
    if not scale_params.get("nums"):
        return

    if scale_params["method"] == "normalize":
        mins = dict(zip(scale_params["nums"], scale_params["min"]))
        maxs = dict(zip(scale_params["nums"], scale_params["max"]))
        for col in scale_params["nums"]:
            if col in enc_df.columns:
                values = pd.to_numeric(enc_df[col], errors="coerce")
                denom = (maxs[col] - mins[col]) or 1.0
                enc_df[col] = (values - mins[col]) / denom
    else:
        means = dict(zip(scale_params["nums"], scale_params["mean"]))
        scales = dict(zip(scale_params["nums"], scale_params["scale"]))
        for col in scale_params["nums"]:
            if col in enc_df.columns:
                values = pd.to_numeric(enc_df[col], errors="coerce")
                denom = scales[col] or 1.0
                enc_df[col] = (values - means[col]) / denom


def build_experiment_schema(df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    """Build the input-form schema for the interactive experiment page."""
    schema: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            schema.append(_numeric_field(col, series))
        else:
            schema.append(
                {
                    "name": col,
                    "label": col.replace("_", " ").title(),
                    "type": "categorical",
                    "options": sorted(str(x) for x in series.dropna().unique().tolist()),
                }
            )
    return schema


def _numeric_field(col: str, series: pd.Series) -> dict[str, Any]:
    s_num = pd.to_numeric(series, errors="coerce")
    integer_like = pd.api.types.is_integer_dtype(series) or (
        (s_num.dropna() % 1 == 0).all()
    )
    default = float(np.nanmedian(s_num))
    return {
        "name": col,
        "label": col.replace("_", " ").title(),
        "type": "number",
        "min": float(np.nanmin(s_num)),
        "max": float(np.nanmax(s_num)),
        "step": 1 if integer_like else "any",
        "default": int(round(default)) if integer_like else default,
    }
