"""Dataset preprocessing pipeline.

Pure data-transformation logic extracted from the Flask routes so it can be
unit-tested without a web server. The behaviour intentionally matches the
original prototype step for step (column cleaning, missing/duplicate removal,
encoding, scaling, outlier handling) so results are unchanged.

NOTE ON METHODOLOGY: scaling/encoding here is fit on the whole dataset, before
the later train/test split. That can leak information from the test set into
the scaler. The behaviour is preserved to match the original tool, but see the
README ("Known limitations") for the recommended fix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


def normalize_names(cols) -> pd.Index:
    """Lower-case, trim and underscore column names."""
    return pd.Index(cols).str.strip().str.lower().str.replace(" ", "_")


@dataclass
class PreprocessResult:
    """Everything a caller needs after running the pipeline."""

    df: pd.DataFrame
    summary: list[str]
    original_columns: list[str]
    encode_method_used: str | None = None
    onehot_categories: dict[str, list[str]] = field(default_factory=dict)
    label_mapping: dict[str, dict[str, int]] = field(default_factory=dict)
    encoded_to_source: dict[str, str] = field(default_factory=dict)
    scale_params: dict[str, Any] = field(default_factory=dict)


def _label_like_columns(df: pd.DataFrame, numeric_cols: list[str]) -> list[str]:
    """Heuristically find integer columns that look like class labels.

    These are protected from scaling so we do not accidentally rescale the
    target (or a target-like column) before it has been chosen.
    """
    n_rows = len(df)
    uniq_cap = max(2, min(10, int(0.05 * n_rows)))
    label_like = []
    for col in numeric_cols:
        if pd.api.types.is_integer_dtype(df[col]):
            if df[col].nunique(dropna=True) <= uniq_cap:
                label_like.append(col)
    return label_like


def run_preprocessing(
    df: pd.DataFrame,
    steps: list[str],
    *,
    encode_method: str | None = None,
    scale_method: str = "standardize",
    outlier_method: str | None = None,
    selected_target: str | None = None,
) -> PreprocessResult:
    """Apply the chosen preprocessing steps and return the cleaned frame."""
    summary: list[str] = []

    if "clean" in steps:
        df.columns = normalize_names(df.columns)
        summary.append("Cleaned column names")

    if "missing" in steps:
        before = df.shape[0]
        df = df.dropna()
        summary.append(f"Dropped missing: {before} \u2192 {df.shape[0]} rows")

    if "duplicates" in steps:
        before = df.shape[0]
        df = df.drop_duplicates()
        summary.append(f"Dropped duplicates: {before} \u2192 {df.shape[0]} rows")

    # Snapshot column names before encoding so the experiment page can rebuild
    # the original input form.
    original_columns = df.columns.tolist()

    result = PreprocessResult(df=df, summary=summary, original_columns=original_columns)

    if "encode" in steps:
        _apply_encoding(result, encode_method)

    if "scale" in steps:
        _apply_scaling(result, scale_method, selected_target)

    if "outliers" in steps:
        _apply_outliers(result, outlier_method)

    return result


def _apply_encoding(result: PreprocessResult, encode_method: str | None) -> None:
    df = result.df
    pre_encode_df = df.copy()
    cat_cols = pre_encode_df.select_dtypes(include=["object", "category"]).columns

    if encode_method == "label":
        for col in cat_cols:
            encoder = LabelEncoder().fit(pre_encode_df[col].astype(str))
            df[col] = encoder.transform(df[col].astype(str))
            result.label_mapping[col] = {
                cls: int(i) for i, cls in enumerate(encoder.classes_.astype(str))
            }
            result.encoded_to_source[col] = col
        result.summary.append("Label-encoded categorical features")
    else:
        for col in cat_cols:
            cats = sorted(pre_encode_df[col].astype(str).dropna().unique().tolist())
            result.onehot_categories[col] = cats
        df = pd.get_dummies(df)
        for src, cats in result.onehot_categories.items():
            for cat in cats:
                result.encoded_to_source[f"{src}_{cat}"] = src
        result.summary.append("One-Hot encoded categorical features")

    result.df = df
    result.encode_method_used = encode_method or "onehot"


def _apply_scaling(
    result: PreprocessResult, scale_method: str, selected_target: str | None
) -> None:
    df = result.df
    all_nums = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    explicit_exclude = set()
    if selected_target and selected_target in all_nums:
        explicit_exclude.add(selected_target)

    protected = explicit_exclude.union(_label_like_columns(df, all_nums))
    nums = [c for c in all_nums if c not in protected]

    if not nums:
        result.summary.append(
            "No numeric features to scale (target/label-like columns protected)."
        )
    elif scale_method == "normalize":
        scaler = MinMaxScaler().fit(df[nums])
        df[nums] = scaler.transform(df[nums])
        result.scale_params = {
            "method": "normalize",
            "nums": nums,
            "min": scaler.data_min_.tolist(),
            "max": scaler.data_max_.tolist(),
        }
        result.summary.append(f"Normalized numeric features (min\u2013max): {', '.join(nums)}")
    else:
        scaler = StandardScaler().fit(df[nums])
        df[nums] = scaler.transform(df[nums])
        result.scale_params = {
            "method": "standardize",
            "nums": nums,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }
        result.summary.append(f"Standardized numeric features (z-score): {', '.join(nums)}")

    if protected:
        result.summary.append(
            "Skipped scaling on possible label columns: " + ", ".join(sorted(protected))
        )


def _apply_outliers(result: PreprocessResult, outlier_method: str | None) -> None:
    df = result.df
    nums = [
        c
        for c in df.select_dtypes(include=["int64", "float64"]).columns
        if df[c].nunique() > 2
    ]
    if not nums:
        return

    q1 = df[nums].quantile(0.25)
    q3 = df[nums].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (df[nums] < lower) | (df[nums] > upper)

    if outlier_method == "remove":
        before = df.shape[0]
        df = df[~mask.any(axis=1)]
        result.summary.append(f"Removed outliers: {before} \u2192 {df.shape[0]} rows")
    elif outlier_method == "cap":
        df[nums] = df[nums].clip(lower=lower, upper=upper, axis=1)
        result.summary.append("Capped outliers to 1.5\u00d7IQR bounds")
    else:
        scaler = RobustScaler()
        scaled = scaler.fit_transform(df[nums])
        scaled_df = pd.DataFrame(scaled, columns=nums)
        imputed = KNNImputer(n_neighbors=5).fit_transform(scaled_df)
        df[nums] = scaler.inverse_transform(imputed)
        result.summary.append("Applied RobustScaler + KNN imputation on numeric features")

    result.df = df
