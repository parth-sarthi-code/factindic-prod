"""FastAPI product interface wrapping the existing FactIndic v4 A-H pipeline."""

from factindic.api.app import app, create_app
from factindic.api.service import FactIndicRuntimeService

__all__ = ["app", "create_app", "FactIndicRuntimeService"]
