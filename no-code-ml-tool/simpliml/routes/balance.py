"""Class-balancing routes and cross-validation fold configuration."""
from __future__ import annotations

import os

import pandas as pd
from flask import jsonify, render_template, request, session

from .. import workspace
from ..services import balancing


def _revert_to_original_filename(name: str) -> str:
    """Strip a trailing ``_balanced`` so we reload the unbalanced training set."""
    if name.endswith("_balanced.csv"):
        return name[: -len("_balanced.csv")] + ".csv"
    return name


def register(app) -> None:
    @app.route("/class-balance", methods=["GET"])
    def class_balance():
        if "train_file_orig" not in session and session.get("train_file"):
            session["train_file_orig"] = session["train_file"]

        if session.get("train_file_orig"):
            orig = _revert_to_original_filename(session["train_file_orig"])
            session["train_file"] = orig
            session["train_file_orig"] = orig

        session.pop("balance_method", None)
        session.pop("class_counts_after", None)

        df = pd.read_csv(workspace.path_in_workspace(session["train_file"]))
        target = balancing.resolve_target(df, session.get("selected_target"))
        session["selected_target"] = target

        counts = df[target].value_counts().to_dict()
        session["class_counts_before"] = {str(k): int(v) for k, v in counts.items()}
        return render_template("class_balance.html", counts=counts)

    @app.route("/class-balance-data", methods=["POST"])
    def class_balance_data():
        data = request.get_json() or {}
        method = data.get("method")
        percent = int(data.get("percent", 50))

        train_filename = _revert_to_original_filename(session.get("train_file", ""))
        train_path = workspace.path_in_workspace(train_filename)
        df = pd.read_csv(train_path)

        try:
            target = balancing.resolve_target(df, session.get("selected_target"))
        except KeyError as exc:
            return jsonify(error=str(exc)), 400
        session["selected_target"] = target

        try:
            balanced_df = balancing.balance_dataset(df, target, method, percent)
        except Exception as exc:  # SMOTE/sampling can fail on tiny classes
            return jsonify(error=str(exc)), 400

        new_counts = balanced_df[target].value_counts().to_dict()
        session["balance_method"] = method
        session["class_counts_after"] = {str(k): int(v) for k, v in new_counts.items()}

        base = os.path.splitext(train_path)[0]
        balanced_path = f"{base}_balanced.csv"
        balanced_df.to_csv(balanced_path, index=False)
        session["train_file"] = os.path.basename(balanced_path)

        return jsonify(counts=new_counts)

    @app.route("/set_cv_folds", methods=["POST"])
    def set_cv_folds():
        data = request.get_json() or {}
        try:
            folds = int(data.get("folds", 5))
        except (TypeError, ValueError):
            folds = 5
        session["cv_folds"] = folds
        return jsonify(success=True)
