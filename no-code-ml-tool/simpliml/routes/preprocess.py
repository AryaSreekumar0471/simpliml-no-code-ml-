"""Preprocessing and exploratory-data-analysis routes."""
from __future__ import annotations

import os

import pandas as pd
from flask import jsonify, render_template, request, send_file, send_from_directory, session

from .. import workspace
from ..services import preprocessing
from ..services.plots import numeric_boxplot_png


def register(app) -> None:
    @app.route("/preprocess_page")
    def preprocess_page():
        return render_template("preprocess.html")

    @app.route("/missing_data_data")
    def missing_data_data():
        path = workspace.upload_path()
        if not path:
            return jsonify(error="No dataset uploaded"), 400
        counts = pd.read_csv(path).isna().sum().to_dict()
        return jsonify(data=counts)

    @app.route("/categorical_count_data")
    def categorical_count_data():
        path = workspace.upload_path()
        if not path:
            return jsonify(error="No dataset uploaded"), 400
        df = pd.read_csv(path)
        result = {
            col: df[col].fillna("Missing").value_counts().to_dict()
            for col in df.select_dtypes(include=["object", "category"]).columns
        }
        return jsonify(data=result)

    @app.route("/boxplot")
    def boxplot():
        path = workspace.upload_path()
        if not path:
            return ("", 204)
        buffer = numeric_boxplot_png(pd.read_csv(path))
        if buffer is None:
            return ("", 204)
        return send_file(buffer, mimetype="image/png")

    @app.route("/run_preprocessing", methods=["POST"])
    def run_preprocessing():
        path = workspace.upload_path()
        if not path:
            return jsonify(error="No dataset uploaded"), 400

        body = request.get_json() or {}
        steps = body.get("steps", [])
        df = pd.read_csv(path)

        result = preprocessing.run_preprocessing(
            df,
            steps,
            encode_method=body.get("encode_method"),
            scale_method=body.get("scale_method", "standardize"),
            outlier_method=body.get("outlier_method"),
            selected_target=session.get("selected_target"),
        )

        session["original_columns_for_experiment"] = result.original_columns
        if "encode" in steps:
            session["encode_method_used"] = result.encode_method_used
            session["onehot_categories"] = result.onehot_categories
            session["label_mapping"] = result.label_mapping
            session["encoded_to_source"] = result.encoded_to_source
        if result.scale_params:
            session["scale_params"] = result.scale_params

        cleaned_path = workspace.cleaned_path()
        result.df.to_csv(cleaned_path, index=False)
        cleaned_file = os.path.basename(cleaned_path)

        session["preprocess"] = {
            "steps": steps,
            "encode_method": body.get("encode_method"),
            "scale_method": body.get("scale_method", "standardize"),
            "outlier_method": body.get("outlier_method"),
        }
        session["preprocess_summary"] = result.summary
        session["cleaned_file"] = cleaned_file

        preview_html = result.df.head().to_html(classes="table table-striped", index=False)
        return jsonify(
            status="done",
            summary=result.summary,
            preview=preview_html,
            cleaned_file=cleaned_file,
        )

    @app.route("/download_cleaned/<filename>")
    def download_cleaned(filename):
        return send_from_directory(
            directory=workspace.workspace_dir(),
            path=filename,
            as_attachment=True,
            mimetype="text/csv",
        )
