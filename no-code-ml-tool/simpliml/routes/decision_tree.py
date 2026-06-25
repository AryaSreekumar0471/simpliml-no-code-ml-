"""Decision Tree training, report download and plot routes."""
from __future__ import annotations

from flask import jsonify, render_template, request, send_file

from ..services import training
from ..services.plots import (
    confusion_matrix_figure,
    decision_tree_figure,
    feature_importance_figure,
)
from ..services.reporting import build_report_workbook
from .helpers import (
    XLSX_MIMETYPE,
    cv_folds,
    gather_report_context,
    plotly_response,
    report_filename,
    training_xy,
)


def register(app) -> None:
    @app.route("/train_decision_tree")
    def train_decision_tree():
        return render_template("train_decision_tree.html")

    @app.route("/api/train_decision_tree", methods=["POST"])
    def api_train_decision_tree():
        _, X, y = training_xy()
        model = training.make_model("decision_tree")
        return jsonify(training.cross_validated_metrics(model, X, y, cv_folds()))

    @app.route("/download_results", methods=["POST"])
    def download_results():
        metrics = (request.get_json(silent=True) or {}).get("metrics", {})
        context = gather_report_context(metrics, "Decision Tree")
        workbook = build_report_workbook(context)
        return send_file(
            workbook,
            as_attachment=True,
            download_name=report_filename("Decision Tree"),
            mimetype=XLSX_MIMETYPE,
        )

    @app.route("/plot/decision_tree")
    def plot_decision_tree():
        _, X, y = training_xy()
        return plotly_response(decision_tree_figure(X, y))

    @app.route("/plot/feature_importance")
    def plot_feature_importance():
        _, X, y = training_xy()
        return plotly_response(feature_importance_figure(X, y))

    @app.route("/plot/confusion_matrix")
    def plot_confusion_matrix():
        from sklearn.model_selection import cross_val_predict

        _, X, y = training_xy()
        preds = cross_val_predict(training.make_model("decision_tree"), X, y, cv=cv_folds())
        return plotly_response(confusion_matrix_figure(y, preds, "Confusion Matrix"))
