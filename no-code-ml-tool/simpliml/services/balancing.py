"""Class-balancing logic and the shared target-column resolver.

The target resolver was copy-pasted in two places in the original ``app.py``;
it is defined once here. The balancing strategies (under / over / both) match
the original behaviour exactly.
"""
from __future__ import annotations

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


def _norm(value) -> str | None:
    """Normalise a column name for tolerant matching (BOM/case/space)."""
    if value is None:
        return None
    return str(value).lstrip("\ufeff").strip().lower()


def resolve_target(df: pd.DataFrame, requested_target: str | None) -> str:
    """Return the real column name for ``requested_target``.

    Matching is tolerant of case, surrounding whitespace and a leading BOM.
    If no match is found, fall back to a single integer column with few unique
    values (a typical label column). Raises ``KeyError`` if it cannot decide.
    """
    col_map = {_norm(c): c for c in df.columns}
    key = _norm(requested_target)
    if key in col_map:
        return col_map[key]

    n_rows = len(df)
    uniq_cap = max(2, min(10, int(0.05 * n_rows)))
    candidates = [
        c
        for c in df.columns
        if pd.api.types.is_integer_dtype(df[c]) and df[c].nunique(dropna=True) <= uniq_cap
    ]
    if len(candidates) == 1:
        return candidates[0]

    raise KeyError(f"Target '{requested_target}' not found in this dataset.")


def class_counts(df: pd.DataFrame, target: str) -> dict[str, int]:
    """Return ``{class_label: count}`` with string keys."""
    return {str(k): int(v) for k, v in df[target].value_counts().to_dict().items()}


def balance_dataset(
    df: pd.DataFrame, target: str, method: str, percent: int = 50
) -> pd.DataFrame:
    """Return a class-balanced copy of ``df`` using the chosen ``method``.

    ``method`` is one of ``'under'``, ``'over'`` or ``'both'``. For ``'both'``
    every class is capped at ``percent`` of the largest class, then any class
    below that target is oversampled with SMOTE (multiclass-safe).
    """
    X = df.drop(columns=[target])
    y = df[target]

    if method == "under":
        X_res, y_res = RandomUnderSampler(
            sampling_strategy="auto", random_state=42
        ).fit_resample(X, y)
    elif method == "over":
        X_res, y_res = SMOTE(sampling_strategy="auto", random_state=42).fit_resample(X, y)
    else:
        X_res, y_res = _balance_both(X, y, percent)

    return pd.concat([pd.DataFrame(X_res), pd.Series(y_res, name=target)], axis=1)


def _balance_both(X: pd.DataFrame, y: pd.Series, percent: int):
    counts = y.value_counts()
    target_n = max(int(counts.max() * (percent / 100.0)), 2)

    under_strategy = {cls: min(int(cnt), target_n) for cls, cnt in counts.items()}
    X_under, y_under = RandomUnderSampler(
        sampling_strategy=under_strategy, random_state=42
    ).fit_resample(X, y)

    counts_under = pd.Series(y_under).value_counts()
    over_strategy = {
        cls: int(target_n) for cls, cnt in counts_under.items() if int(cnt) < target_n
    }
    if not over_strategy:
        return X_under, y_under

    k_safe = max(1, min(5, int(counts_under.min()) - 1))
    return SMOTE(
        sampling_strategy=over_strategy, random_state=42, k_neighbors=k_safe
    ).fit_resample(X_under, y_under)
