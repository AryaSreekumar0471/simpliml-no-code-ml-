"""HTTP route layer.

Route handlers are intentionally thin: they read/write the Flask session,
delegate real work to the service modules, and serialise the result. Each
sub-module exposes a ``register(app)`` function; ``register_all`` wires them
all onto the application in :func:`simpliml.create_app`.
"""
from __future__ import annotations


def register_all(app) -> None:
    # Imported lazily inside the function so the sub-modules can freely import
    # from ``routes.helpers`` without any circular-import problems.
    from . import (
        balance,
        core,
        decision_tree,
        experiment,
        features,
        knn,
        logistic,
        preprocess,
    )

    for module in (
        core,
        preprocess,
        features,
        balance,
        decision_tree,
        knn,
        logistic,
        experiment,
    ):
        module.register(app)
