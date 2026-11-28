#!/usr/bin/env python3
"""Launch the FactIndic FastAPI backend + Gruvbox Material Dark frontend."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve FactIndic v4 local web workbench.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default 8000).")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    args = parser.parse_args()
    uvicorn.run("factindic.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
