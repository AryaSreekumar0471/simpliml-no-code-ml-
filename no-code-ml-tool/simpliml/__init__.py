"""SimpliML application package.

Exposes the :func:`create_app` application factory, which builds and configures
the Flask app, ensures the upload root exists, and registers every route.
"""
from __future__ import annotations

import os

from flask import Flask

from config import Config, get_config
from .routes import register_all

__all__ = ["create_app"]

# Templates and static assets live at the project root (one level above this
# package), matching the original project layout.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_app(config_object: type[Config] | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(_PROJECT_ROOT, "templates"),
        static_folder=os.path.join(_PROJECT_ROOT, "static"),
    )
    app.config.from_object(config_object or get_config())

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    register_all(app)
    return app
