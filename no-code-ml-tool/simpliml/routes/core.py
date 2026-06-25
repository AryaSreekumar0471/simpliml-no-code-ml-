"""Core navigation and file-management routes."""
from __future__ import annotations

import pandas as pd
from flask import jsonify, render_template, request

from .. import workspace


def register(app) -> None:
    @app.route("/")
    def home():
        return render_template("index.html")

    @app.route("/upload", methods=["GET"])
    def upload_page():
        preview = None
        upload_path = workspace.upload_path()
        if request.args.get("preview") == "true" and upload_path:
            df = pd.read_csv(upload_path)
            preview = df.head().to_html(
                classes="table table-striped table-bordered mt-3", index=False
            )
        return render_template("upload.html", preview=preview)

    @app.route("/upload_file", methods=["POST"])
    def upload_file():
        file = request.files.get("dataset")
        if not file or not workspace.is_allowed_upload(file.filename):
            return jsonify(success=False), 400

        # New dataset: forget anything tied to the previous one.
        workspace.clear_dataset_state()
        workspace.save_upload(file)

        from flask import session

        session["dataset_name"] = workspace.upload_name()
        try:
            df = pd.read_csv(
                workspace.upload_path(), nrows=app.config["MAX_PREVIEW_ROWS"]
            )
            session["n_rows_total"] = int(df.shape[0])
            session["n_cols_total"] = int(df.shape[1])
        except Exception:
            session["n_rows_total"] = None
            session["n_cols_total"] = None

        return jsonify(success=True), 200

    @app.route("/delete_file", methods=["POST"])
    def delete_file():
        workspace.delete_current_upload()
        return jsonify(deleted=True), 200

    @app.route("/model_selection")
    def model_selection():
        return render_template("model_selection.html")
