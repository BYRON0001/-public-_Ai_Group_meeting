"""Backend application package."""

__all__ = ["create_app"]


def create_app():
    # Lazy import avoids importing FastAPI stack when only utility modules are needed.
    from .main import create_app as _create_app

    return _create_app()
