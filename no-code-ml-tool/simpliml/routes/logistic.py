"""Logistic Regression training, report download and plot routes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from flask import jsonify, render_template, request, send_file, session
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

from ..services import training
from ..services.plots import (
    confusion_matrix_figure,
    precision_recall_figure,
    roc_curve_figure,
)
from ..services.reporting import build_report_workbook
from .helpers import (
    XLSX_MIMETYPE,
    cv_folds,
    gather_report_context,
    load_training_artifact,
    plotly_response,
    report_filename,
    save_training_artifact,
    training_xy,
)

_ARTIFACT = "logistic_probabilities"


def _binary_encoded_y(y: pd.Series):
    """Return ``y`` encoded to integers and the unique class count."""
    classes = np.unique(y)
    if y.dtype == "O":
        y = LabelEncoder().fit_transform(y)
    elif np.issubdtype(y.dtype, np.number) and len(classes) == 2 and not np.array_equal(
        classes, [0, 1]
    ):
        y = LabelEncoder().fit_transform(y)
    return y, len(classes)


def register(app) -> None:
    @app.route("/train_logistic")
    def train_logistic():
        return render_template("train_logistic.html")

    @app.route("/api/train_logistic", methods=["POST"])
    def api_train_logistic():
        _, X, y = training_xy()
        model = training.make_model("logistic")
        metrics = training.cross_validated_metrics(model, X, y, cv_folds())

        # Out-of-fold probabilities so the ROC matches the reported CV metrics.
        cv = StratifiedKFold(n_splits=cv_folds(), shuffle=True, random_state=42)
        probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        save_training_artifact(
            _ARTIFACT,
            {"y_true": np.asarray(y).tolist(), "proba": np.asarray(probs).tolist()},
        )
        return jsonify(metrics)

    @app.route("/download_results_logistic", methods=["POST"])
    def download_results_logistic():
        metrics = (request.get_json(silent=True) or {}).get("metrics", {})
        context = gather_report_context(metrics, "Logistic Regression")
        workbook = build_report_workbook(context)
        return send_file(
            workbook,
            as_attachment=True,
            download_name=report_filename("Logistic Regression"),
            mimetype=XLSX_MIMETYPE,
        )

    @app.route("/plot/roc_curve")
    def plot_roc_curve():
        try:
            _, X, y = training_xy()
            y_enc, n_classes = _binary_encoded_y(y)
            if n_classes != 2:
                return jsonify(
                    error=f"ROC curve requires binary classification but found {n_classes} classes"
                ), 400

            artifact = load_training_artifact(_ARTIFACT)
            if artifact:
                y_true = np.asarray(artifact["y_true"])
                probs = np.asarray(artifact["proba"], dtype=float)
                # Encode stored labels the same way for consistency.
                y_true, _ = _binary_encoded_y(pd.Series(y_true))
            else:
                cv = StratifiedKFold(n_splits=cv_folds(), shuffle=True, random_state=42)
                probs = cross_val_predict(
                    training.make_model("logistic"), X, y_enc, cv=cv,
                    method="predict_proba",
                )[:, 1]
                y_true = y_enc

            return plotly_response(roc_curve_figure(y_true, probs))
        except Exception as exc:  # noqa: BLE001 - surface error to the client
            return jsonify(error=str(exc)), 500

    @app.route("/plot/precision_recall")
    def plot_precision_recall():
        try:
            _, X, y = training_xy()
            y_enc, n_classes = _binary_encoded_y(y)
            if n_classes != 2:
                return jsonify(
                    error=(
                        "Precision\u2013Recall curve requires binary classification "
                        f"but found {n_classes} classes"
                    )
                ), 400

            cv = StratifiedKFold(n_splits=cv_folds(), shuffle=True, random_state=42)
            probs = cross_val_predict(
                training.make_model("logistic"), X, y_enc, cv=cv, method="predict_proba"
            )[:, 1]
            return plotly_response(precision_recall_figure(y_enc, probs))
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=str(exc)), 500

    @app.route("/plot/logistic_confusion_matrix")
    def plot_logistic_confusion_matrix():
        try:
            _, X, y = training_xy()
            counts = pd.Series(y).value_counts()
            if len(counts) < 2:
                return jsonify(
                    error="Confusion matrix needs at least two classes in the target"
                ), 400

            n_splits = max(2, min(cv_folds(), int(counts.min())))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            preds = cross_val_predict(training.make_model("logistic"), X, y, cv=cv)
            fig = confusion_matrix_figure(
                y, preds, f"Logistic Regression Confusion Matrix (CV={n_splits})"
            )
            return plotly_response(fig)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=str(exc)), 500
