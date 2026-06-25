"""Development entry point for SimpliML.

Run with:  python run.py
For production use a WSGI server, e.g.:  gunicorn "run:app"
"""
from simpliml import create_app

app = create_app()

if __name__ == "__main__":
    # debug is driven by SIMPLIML_ENV (see config.py); never hard-code True.
    app.run(debug=app.config.get("DEBUG", False))
