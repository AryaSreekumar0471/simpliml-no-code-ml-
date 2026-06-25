"""Helpers shared across route modules."""
from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import plotly
from flask import Response, current_app, session

from .. import workspace


def plotly_response(fig) -> Response:
    """Serialise a Plotly figure to a JSON ``Response`` (data + layout)."""
    fig_json = fig.to_plotly_json()
    body = json.dumps(
        {"data": fig_json["data"], "layout": fig_json["layout"]},
        cls=plotly.utils.PlotlyJSONEncoder,
    )
    return Response(body, mimetype="application/json")


def cv_folds() -> int:
    """Current cross-validation fold count from the session."""
    return int(session.get("cv_folds", current_app.config["DEFAULT_CV_FOLDS"]))


def train_dataframe() -> pd.DataFrame:
    """Load the active training file for this session."""
    train_path = workspace.path_in_workspace(session["train_file"])
    return pd.read_csv(train_path)


def training_xy():
    """Return ``(df, X, y)`` for the selected features/target."""
    df = train_dataframe()
    return df, df[session["selected_features"]], df[session["selected_target"]]


def gather_report_context(metrics: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Collect everything the Excel report builder needs from the session."""
    dataset_name = (
        session.get("dataset_name")
        or session.get("cleaned_file")
        or session.get("train_file", "\u2014")
    )
    return {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "target": session.get("selected_target", "\u2014"),
        "features": session.get("selected_features", []),
        "cv_folds": session.get("cv_folds", current_app.config["DEFAULT_CV_FOLDS"]),
        "split_ratio": session.get("split_ratio") or {},
        "train_size": session.get("train_size", "\u2014"),
        "test_size": session.get("test_size", "\u2014"),
        "preprocess_summary": session.get("preprocess_summary", []),
        "balance_method": session.get("balance_method"),
        "before": session.get("class_counts_before", {}),
        "after": session.get("class_counts_after", {}),
        "metrics": metrics,
    }


def report_filename(model_name: str) -> str:
    return f"{model_name.replace(' ', '_').lower()}_results.xlsx"


XLSX_MIMETYPE = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)


def save_training_artifact(name: str, obj) -> None:
    """Persist a small JSON artifact (e.g. ROC arrays) in the workspace.

    The original code stored these inside the session cookie, which silently
    breaks once they exceed the ~4 KB cookie limit. Writing them to the
    per-session workspace folder keeps the cookie small and the data reliable.
    """
    path = os.path.join(workspace.workspace_dir(), f"{name}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle)


def load_training_artifact(name: str):
    """Load a JSON artifact written by :func:`save_training_artifact`."""
    path = os.path.join(workspace.workspace_dir(), f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
