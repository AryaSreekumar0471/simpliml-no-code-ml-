"""Interactive 'experiment' routes for testing single predictions."""
from __future__ import annotations

import os

import pandas as pd
from flask import jsonify, render_template, request, session

from .. import workspace
from ..services import training
from ..services.preprocessing import normalize_names


def register(app) -> None:
    @app.route("/experiment/<model_name>", methods=["GET"])
    def show_experiment_generic(model_name):
        if not session.get("selected_features"):
            return "Please select features and train first.", 400

        upload_path = workspace.upload_path()
        if not upload_path or not os.path.exists(upload_path):
            return "Please upload data first.", 400

        df_raw = pd.read_csv(upload_path)
        steps = (session.get("preprocess") or {}).get("steps", [])
        if "clean" in steps:
            df_raw.columns = normalize_names(df_raw.columns)

        encoded_to_source = session.get("encoded_to_source", {}) or {}
        source_cols: list[str] = []
        for col in session.get("selected_features", []):
            src = encoded_to_source.get(col, col)
            if src not in source_cols and src in df_raw.columns:
                source_cols.append(src)

        schema = training.build_experiment_schema(df_raw, source_cols)
        return render_template(
            "experiment_generic.html", schema=schema, model_name=model_name
        )

    @app.route("/experiment/<model_name>/predict", methods=["POST"])
    def experiment_generic_predict(model_name):
        payload = request.get_json(silent=True) or {}

        df = pd.read_csv(workspace.path_in_workspace(session["train_file"]))
        X = df[session["selected_features"]]
        y = df[session["selected_target"]]

        try:
            model = training.make_model(model_name)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        model.fit(X, y)

        row = training.payload_to_model_row(
            payload,
            steps=(session.get("preprocess") or {}).get("steps", []),
            encode_method=session.get("encode_method_used", "onehot"),
            onehot_categories=session.get("onehot_categories") or {},
            label_mapping=session.get("label_mapping") or {},
            scale_params=session.get("scale_params") or {},
            feature_columns=session.get("selected_features", []),
        )

        pred = model.predict(row)[0]
        try:
            prediction = int(pred)
        except (TypeError, ValueError):
            prediction = str(pred)

        if hasattr(model, "predict_proba"):
            return jsonify(
                prediction=prediction, probabilities=model.predict_proba(row)[0].tolist()
            )
        return jsonify(prediction=prediction)
