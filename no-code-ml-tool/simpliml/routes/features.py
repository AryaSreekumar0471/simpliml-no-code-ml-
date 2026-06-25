"""Feature/target selection and train/test split routes."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from flask import (
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sklearn.model_selection import train_test_split

from .. import workspace


def register(app) -> None:
    @app.route("/select_features", methods=["GET", "POST"])
    def select_features():
        path = workspace.active_dataset_path()

        if request.method == "POST":
            data = request.get_json() or {}
            target = data.get("target")
            features = [f for f in data.get("features", []) if f != target]
            if not features or not target:
                return (
                    jsonify(
                        success=False,
                        message="Select at least one feature and exactly one target",
                    ),
                    400,
                )
            session["selected_features"] = features
            session["selected_target"] = target
            return jsonify(success=True), 200

        columns = pd.read_csv(path).columns.tolist()
        return render_template("select_features.html", columns=columns)

    @app.route("/feature_distribution_data/<path:feature>")
    def feature_distribution_data(feature):
        path = workspace.active_dataset_path()
        series = pd.read_csv(path)[feature]
        target = session.get("selected_target")

        if feature == target or not pd.api.types.is_numeric_dtype(series):
            counts = series.fillna("Missing").value_counts().to_dict()
            if feature == target:
                counts = series.value_counts().to_dict()
            return jsonify(type="categorical", counts=counts)

        raw_counts, raw_bins = np.histogram(series.dropna(), bins=10)
        return jsonify(
            type="numeric",
            bins=[float(x) for x in raw_bins],
            counts=[int(x) for x in raw_counts],
        )

    @app.route("/data_overview", methods=["GET", "POST"])
    def data_overview():
        path = workspace.active_dataset_path()
        df = pd.read_csv(path)

        if request.method == "POST":
            if request.form.get("action") == "reselect":
                return redirect(url_for("select_features"))
            if "ratio" in request.form:
                return _perform_split(df, path, int(request.form["ratio"]))

        return render_template(
            "data_overview.html",
            features=session.get("selected_features", []),
            target=session.get("selected_target", ""),
            default_ratio=70,
            total_rows=len(df),
        )


def _perform_split(df: pd.DataFrame, path: str, ratio: int):
    train_size = ratio / 100.0
    target_col = session.get("selected_target")

    train_df, test_df = train_test_split(
        df, train_size=train_size, random_state=42, stratify=df[target_col]
    )

    base = os.path.splitext(path)[0]
    train_path = f"{base}_train.csv"
    test_path = f"{base}_test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    session["train_file"] = os.path.basename(train_path)
    session["test_file"] = os.path.basename(test_path)
    session["split_ratio"] = {"train": train_size, "test": 1 - train_size}
    session["train_size"] = int(train_df.shape[0])
    session["test_size"] = int(test_df.shape[0])

    return redirect(url_for("class_balance"))
