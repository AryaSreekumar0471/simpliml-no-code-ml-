"""K-Nearest-Neighbour training, report download and plot routes."""
from __future__ import annotations

from flask import jsonify, render_template, request, send_file, session

from ..services import training
from ..services.plots import (
    confusion_matrix_figure,
    decision_boundary_figure,
    error_vs_k_figure,
)
from ..services.reporting import build_report_workbook
from .helpers import (
    XLSX_MIMETYPE,
    cv_folds,
    gather_report_context,
    plotly_response,
    report_filename,
    train_dataframe,
    training_xy,
)


def register(app) -> None:
    @app.route("/train_knn")
    def train_knn():
        return render_template("train_knn.html")

    @app.route("/api/train_knn", methods=["POST"])
    def api_train_knn():
        _, X, y = training_xy()
        model = training.make_model("knn")
        return jsonify(training.cross_validated_metrics(model, X, y, cv_folds()))

    @app.route("/download_results_knn", methods=["POST"])
    def download_results_knn():
        metrics = (request.get_json(silent=True) or {}).get("metrics", {})
        context = gather_report_context(metrics, "KNN")
        workbook = build_report_workbook(context)
        return send_file(
            workbook,
            as_attachment=True,
            download_name=report_filename("KNN"),
            mimetype=XLSX_MIMETYPE,
        )

    @app.route("/plot/error_vs_k")
    def plot_error_vs_k():
        _, X, y = training_xy()
        return plotly_response(error_vs_k_figure(X, y))

    @app.route("/plot/decision_boundary")
    def plot_decision_boundary():
        df = train_dataframe()
        return plotly_response(
            decision_boundary_figure(
                df, session["selected_features"], session["selected_target"]
            )
        )

    @app.route("/plot/knn_confusion_matrix")
    def plot_knn_confusion_matrix():
        from sklearn.model_selection import cross_val_predict

        _, X, y = training_xy()
        preds = cross_val_predict(training.make_model("knn"), X, y, cv=cv_folds())
        return plotly_response(confusion_matrix_figure(y, preds, "KNN Confusion Matrix"))
