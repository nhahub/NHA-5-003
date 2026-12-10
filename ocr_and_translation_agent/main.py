"""ASGI entry point:   uvicorn main:app --reload   (run from the project root)

Note: the variable `app` below shadows the `app` package name inside THIS file only; keep all
`from app... import` statements above it.
"""
from app.api.main import create_app

app = create_app()
