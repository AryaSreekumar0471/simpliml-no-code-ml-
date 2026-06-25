"""Excel report generation.

The original code had three almost identical ~120-line functions
(``download_results``, ``download_results_knn``, ``download_results_logistic``).
They are unified here into one ``build_report_workbook`` that takes the model
name and the gathered context, so the routes become three-line calls.
"""
from __future__ import annotations

import io
from typing import Any

import pandas as pd
from openpyxl.styles import Alignment

_METHOD_LABELS = {
    "under": "Undersampling",
    "over": "Oversampling",
    "both": "Both over and under sampling",
}

_LEFT = Alignment(horizontal="left", vertical="top", wrap_text=True)


def _split_ratio_str(split_ratio: dict[str, float] | None) -> str:
    if split_ratio and "train" in split_ratio and "test" in split_ratio:
        return f"{int(round(split_ratio['train'] * 100))} : {int(round(split_ratio['test'] * 100))}"
    return "\u2014"


def _build_rows(ctx: dict[str, Any]) -> list[tuple[str, str, Any]]:
    rows: list[tuple[str, str, Any]] = []
    add = rows.append

    add(("Model Summary", "Model", ctx["model_name"]))
    add(("Model Summary", "Dataset", ctx["dataset_name"]))
    add(("Model Summary", "Target", ctx["target"]))
    add(("Model Summary", "Features", ", ".join(ctx["features"])))
    add(("Model Summary", "Cross-Validation Folds", ctx["cv_folds"]))

    add(("Data Split", "Train/Test Split", _split_ratio_str(ctx["split_ratio"])))
    add(("Data Split", "Train set size", ctx["train_size"]))
    add(("Data Split", "Test set size", ctx["test_size"]))

    add(("Class Balancing", "Method", ctx["balance_method"]))
    for label, counts in (("Before", ctx["before"]), ("After", ctx["after"])):
        for cls, value in sorted(counts.items(), key=lambda kv: str(kv[0])):
            add(("Class Balancing", f"{label} - Class {cls}", value))

    if ctx["preprocess_summary"]:
        for i, step in enumerate(ctx["preprocess_summary"], 1):
            add(("Preprocessing", f"Step {i}", step))
    else:
        add(("Preprocessing", "Steps", "None"))

    metrics = ctx["metrics"]
    add(("Results", "Accuracy", metrics.get("accuracy")))
    add(("Results", "Accuracy Std", metrics.get("accuracy_std")))
    add(("Results", "Precision", metrics.get("precision")))
    add(("Results", "Recall", metrics.get("recall")))
    add(("Results", "F1-score", metrics.get("f1")))
    return rows


def build_report_workbook(ctx: dict[str, Any]) -> io.BytesIO:
    """Build the multi-sheet Excel report and return it as an in-memory buffer.

    ``ctx`` must contain: model_name, dataset_name, target, features (list),
    cv_folds, split_ratio (dict|None), train_size, test_size,
    preprocess_summary (list), balance_method (raw code or None),
    before (dict), after (dict), metrics (dict).
    """
    ctx = dict(ctx)  # shallow copy so we can normalise without side effects
    ctx["balance_method"] = _METHOD_LABELS.get(
        ctx.get("balance_method"),
        "None" if not ctx.get("balance_method") else ctx["balance_method"],
    )

    rows = _build_rows(ctx)
    df_report = pd.DataFrame(rows, columns=["Section", "Field", "Value"])

    df_summary = df_report[df_report["Section"] == "Model Summary"][["Field", "Value"]]
    df_metrics = df_report[df_report["Section"] == "Results"][["Field", "Value"]].T
    if not df_metrics.empty:
        df_metrics.columns = df_metrics.iloc[0]
        df_metrics = df_metrics[1:].reset_index(drop=True)
    df_preproc = pd.DataFrame(
        {"Preprocessing Steps": ctx["preprocess_summary"] or ["None"]}
    )

    classes = sorted(set(ctx["before"]) | set(ctx["after"]))
    df_balance = pd.DataFrame(
        {
            "Class": classes,
            "Before": [ctx["before"].get(c, 0) for c in classes],
            "After": [ctx["after"].get(c, 0) for c in classes],
        }
    )
    df_features = pd.DataFrame({"Features": ctx["features"]})

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_report.to_excel(writer, index=False, sheet_name="Report (All-in-one)")
        df_summary.to_excel(writer, index=False, sheet_name="Summary")
        df_metrics.to_excel(writer, index=False, sheet_name="Metrics")
        df_preproc.to_excel(writer, index=False, sheet_name="Preprocessing")
        df_balance.to_excel(writer, index=False, sheet_name="Class Balance")
        df_features.to_excel(writer, index=False, sheet_name="Features")

        report_ws = writer.sheets["Report (All-in-one)"]
        report_ws.column_dimensions["A"].width = 22
        report_ws.column_dimensions["B"].width = 28
        report_ws.column_dimensions["C"].width = 80

        for sheet in writer.sheets.values():
            for row in sheet.iter_rows(
                min_row=1, max_row=sheet.max_row, min_col=1, max_col=sheet.max_column
            ):
                for cell in row:
                    cell.alignment = _LEFT

    buffer.seek(0)
    return buffer
