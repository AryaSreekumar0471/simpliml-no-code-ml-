"""Figure builders for every visualisation in the tool.

Each function returns either a Plotly ``Figure`` or a PNG byte buffer. The
Flask routes are responsible for serialising them, which keeps all plotting
logic free of web concerns and easy to test.
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objs as go  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402


def numeric_boxplot_png(df: pd.DataFrame) -> io.BytesIO | None:
    """Box plots of all numeric features as a PNG buffer (or None if none)."""
    nums = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if not nums:
        return None
    fig, ax = plt.subplots(figsize=(len(nums) * 0.8, 4))
    df[nums].boxplot(ax=ax, vert=False)
    ax.set_title("Box Plots of Numeric Features")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return buffer


def decision_tree_figure(X: pd.DataFrame, y: pd.Series) -> go.Figure:
    """Render the top levels of a fitted decision tree as a Plotly image."""
    clf = DecisionTreeClassifier(random_state=42).fit(X, y)
    fig_mpl, ax = plt.subplots(figsize=(16, 6), dpi=100)
    plot_tree(
        clf,
        max_depth=4,
        feature_names=X.columns,
        class_names=[str(c) for c in np.unique(y)],
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    fig_mpl.tight_layout()
    buffer = io.BytesIO()
    fig_mpl.savefig(buffer, format="png", dpi=100)
    plt.close(fig_mpl)
    buffer.seek(0)

    img_arr = np.array(Image.open(buffer))
    fig = px.imshow(img_arr)
    fig.update_xaxes(visible=False).update_yaxes(visible=False)
    fig.update_layout(
        title="Decision Tree (Top 4 Levels)",
        margin=dict(l=10, r=10, t=40, b=10),
        autosize=True,
    )
    return fig


def feature_importance_figure(X: pd.DataFrame, y: pd.Series) -> go.Figure:
    """Horizontal bar chart of decision-tree feature importances."""
    clf = DecisionTreeClassifier(random_state=42).fit(X, y)
    pairs = sorted(
        zip(X.columns.tolist(), clf.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    names, importances = zip(*pairs) if pairs else ([], [])
    fig = go.Figure(
        go.Bar(
            x=list(importances),
            y=list(names),
            orientation="h",
            marker_color="rgba(0,123,255,0.8)",
        )
    )
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=200, r=50, t=50, b=50),
        height=500,
    )
    return fig


def confusion_matrix_figure(y_true, preds, title: str) -> go.Figure:
    """Heatmap confusion matrix for any classifier's predictions."""
    labels_unique = np.unique(y_true)
    cm = confusion_matrix(y_true, preds, labels=labels_unique)
    labels = [str(c) for c in labels_unique]
    fig = go.Figure(
        go.Heatmap(
            z=cm.tolist(),
            x=labels,
            y=labels,
            colorscale="Blues",
            hoverongaps=False,
            showscale=True,
        )
    )
    fig.update_layout(
        title=title,
        xaxis=dict(title="Predicted", type="category"),
        yaxis=dict(title="Actual", type="category", autorange="reversed"),
        margin=dict(l=60, r=60, t=50, b=50),
    )
    return fig


def error_vs_k_figure(X: pd.DataFrame, y: pd.Series) -> go.Figure:
    """Train/validation error rate across k for KNN."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    ks = list(range(1, 31))
    train_err, val_err = [], []
    for k in ks:
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        train_err.append(1 - model.score(X_train, y_train))
        val_err.append(1 - model.score(X_val, y_val))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=train_err, mode="lines+markers", name="Train Error"))
    fig.add_trace(go.Scatter(x=ks, y=val_err, mode="lines+markers", name="Validation Error"))
    fig.update_layout(
        title="Error vs. k",
        xaxis_title="Number of Neighbors (k)",
        yaxis_title="Error Rate",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def decision_boundary_figure(df: pd.DataFrame, features: list[str], target: str) -> go.Figure:
    """2D PCA decision boundary for a KNN model (sampled for speed)."""
    if len(df) > 2000:
        df = df.sample(n=2000, random_state=42)
    X = df[features]
    y = df[target]

    encoder = None
    if y.dtype == "O" or isinstance(y.iloc[0], str):
        encoder = LabelEncoder()
        y_encoded = encoder.fit_transform(y)
    else:
        y_encoded = y.to_numpy()

    model = KNeighborsClassifier(n_neighbors=5).fit(X, y)
    pca = PCA(n_components=2)
    X2d = pca.fit_transform(X)

    x_min, x_max = X2d[:, 0].min() - 1, X2d[:, 0].max() + 1
    y_min, y_max = X2d[:, 1].min() - 1, X2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200)
    )
    grid_orig = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])
    grid_df = pd.DataFrame(grid_orig, columns=X.columns)
    pred = model.predict(grid_df)

    if encoder is not None:
        Z = encoder.transform(pred).reshape(xx.shape)
    else:
        Z = pred.reshape(xx.shape).astype(float)

    fig = go.Figure(
        [
            go.Contour(
                x=xx[0, :].tolist(),
                y=yy[:, 0].tolist(),
                z=Z.astype(float).tolist(),
                showscale=False,
                opacity=0.35,
                contours=dict(coloring="heatmap"),
            ),
            go.Scatter(
                x=X2d[:, 0].tolist(),
                y=X2d[:, 1].tolist(),
                mode="markers",
                marker=dict(
                    size=6,
                    color=y_encoded.tolist() if hasattr(y_encoded, "tolist") else y_encoded,
                    showscale=False,
                ),
                name="Points",
            ),
        ]
    )
    fig.update_layout(
        title="KNN Decision Boundary (2D PCA)",
        xaxis_title="PC1",
        yaxis_title="PC2",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def roc_curve_figure(y_true, probs) -> go.Figure:
    """ROC curve from true labels and positive-class probabilities."""
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    subtitle = " (AUC \u2248 0.5: model ~ random)" if abs(roc_auc - 0.5) < 1e-3 else ""

    fig = go.Figure()
    fig.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1,
        line=dict(dash="dash", color="gray"), layer="below",
    )
    fig.add_trace(
        go.Scatter(
            x=np.asarray(fpr, dtype=float).tolist(),
            y=np.asarray(tpr, dtype=float).tolist(),
            mode="lines",
            name=f"ROC (AUC = {roc_auc:.2f})",
        )
    )
    fig.update_layout(
        title=f"ROC Curve{subtitle}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def precision_recall_figure(y_true, probs) -> go.Figure:
    """Precision-recall curve from labels and positive-class probabilities."""
    precision, recall, _ = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall, precision)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.asarray(recall, dtype=float).tolist(),
            y=np.asarray(precision, dtype=float).tolist(),
            mode="lines",
            name=f"AUC = {pr_auc:.2f}",
        )
    )
    fig.update_layout(
        title="Precision\u2013Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig
