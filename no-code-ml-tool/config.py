"""Application configuration.

Settings are read from environment variables so that secrets never have to
live in source control. Sensible development defaults are provided so the app
still runs out-of-the-box for the MSc demonstration.
"""
from __future__ import annotations

import os
import secrets


class Config:
    """Base configuration shared by every environment."""

    # In production set SIMPLIML_SECRET_KEY in the environment. The random
    # fallback keeps local development working but invalidates sessions on
    # restart (which is fine for a single-user demo).
    SECRET_KEY: str = os.environ.get("SIMPLIML_SECRET_KEY", secrets.token_hex(32))

    # Root folder that holds one isolated sub-folder per user session.
    UPLOAD_FOLDER: str = os.environ.get(
        "SIMPLIML_UPLOAD_FOLDER",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads"),
    )

    # Reject anything larger than 200 MB to avoid filling the disk.
    MAX_CONTENT_LENGTH: int = int(
        os.environ.get("SIMPLIML_MAX_UPLOAD_BYTES", 200 * 1024 * 1024)
    )

    # Only CSV uploads are supported by the tool.
    ALLOWED_EXTENSIONS: set[str] = {".csv"}

    # Guard against accidentally loading an enormous file into memory.
    MAX_PREVIEW_ROWS: int = 500_000

    # Default cross-validation folds when the user has not chosen a value.
    DEFAULT_CV_FOLDS: int = 5


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


def get_config() -> type[Config]:
    """Return the config class named by the SIMPLIML_ENV variable."""
    env = os.environ.get("SIMPLIML_ENV", "development").lower()
    return ProductionConfig if env == "production" else DevelopmentConfig
