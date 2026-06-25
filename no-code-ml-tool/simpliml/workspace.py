"""Per-session file workspace.

This module replaces the original module-level ``uploaded_file_path`` global.

The global was the single biggest design flaw in the prototype: because it was
shared by the whole process, two people using the tool at the same time would
overwrite each other's dataset. Here every browser session gets its own
randomly-named sub-folder under ``UPLOAD_FOLDER`` and all of that session's
files (original upload, cleaned copy, train/test splits, balanced data,
training artifacts) live inside it. Nothing is shared between users.

All path handling for the app goes through this module so the rest of the code
never has to know where files physically live.
"""
from __future__ import annotations

import os
import uuid
from typing import Optional

from flask import current_app, session
from werkzeug.utils import secure_filename

# Session keys owned by this module.
_SID_KEY = "sid"
_UPLOAD_NAME_KEY = "upload_name"

# Session keys created elsewhere in the pipeline that belong to one dataset.
# They are cleared whenever a new dataset is uploaded or the current one is
# deleted, so stale state never leaks across datasets.
DATASET_SESSION_KEYS = (
    "preprocess_summary", "preprocess", "cleaned_file",
    "balance_method", "class_counts_before", "class_counts_after",
    "selected_features", "selected_target",
    "train_file", "test_file", "train_file_orig",
    "cv_folds",
    "encode_method_used", "onehot_categories", "label_mapping",
    "encoded_to_source", "scale_params",
    "split_ratio", "train_size", "test_size",
    "dataset_name", "n_rows_total", "n_cols_total",
    "original_columns_for_experiment",
)


def _session_id() -> str:
    """Return this session's id, creating one on first use."""
    sid = session.get(_SID_KEY)
    if not sid:
        sid = uuid.uuid4().hex
        session[_SID_KEY] = sid
    return sid


def workspace_dir() -> str:
    """Absolute path to the current session's private folder (created lazily)."""
    path = os.path.join(current_app.config["UPLOAD_FOLDER"], _session_id())
    os.makedirs(path, exist_ok=True)
    return path


def path_in_workspace(filename: str) -> str:
    """Resolve ``filename`` (a basename) inside the session workspace safely."""
    return os.path.join(workspace_dir(), secure_filename(filename))


def is_allowed_upload(filename: str) -> bool:
    """True if the filename has an allowed extension (case-insensitive)."""
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def save_upload(file_storage) -> str:
    """Persist a Werkzeug ``FileStorage`` upload and remember its name.

    Returns the absolute path the file was written to.
    """
    safe_name = secure_filename(file_storage.filename)
    dest = os.path.join(workspace_dir(), safe_name)
    file_storage.save(dest)
    session[_UPLOAD_NAME_KEY] = safe_name
    return dest


def upload_name() -> Optional[str]:
    """Basename of the currently uploaded dataset, or ``None``."""
    return session.get(_UPLOAD_NAME_KEY)


def upload_path() -> Optional[str]:
    """Absolute path to the current upload, or ``None`` if nothing uploaded."""
    name = upload_name()
    if not name:
        return None
    return os.path.join(workspace_dir(), name)


def cleaned_path() -> Optional[str]:
    """Absolute path to the cleaned dataset (may not exist yet)."""
    src = upload_path()
    if not src:
        return None
    return src.replace(".csv", "_cleaned.csv")


def active_dataset_path() -> Optional[str]:
    """Prefer the cleaned dataset if it exists, else the raw upload."""
    cleaned = cleaned_path()
    if cleaned and os.path.exists(cleaned):
        return cleaned
    return upload_path()


def clear_dataset_state() -> None:
    """Forget everything tied to the previously loaded dataset."""
    for key in DATASET_SESSION_KEYS:
        session.pop(key, None)


def delete_current_upload() -> None:
    """Remove the current upload file (if present) and clear dataset state."""
    path = upload_path()
    if path and os.path.exists(path):
        os.remove(path)
    session.pop(_UPLOAD_NAME_KEY, None)
    clear_dataset_state()
