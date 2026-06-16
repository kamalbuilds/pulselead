"""Entry point: python -m pulselead.serve — launches the FastAPI signal server."""
from __future__ import annotations


def main(host: str = "0.0.0.0", port: int = 8765) -> None:
    try:
        import uvicorn
    except ImportError:
        raise ImportError("uvicorn is required: pip install uvicorn")
    from .server import app
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
