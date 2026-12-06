"""Serve the Textual TUI in the browser with textual-serve: each browser tab starts its own `python main.py`.

Env: CFPB_SERVE_HOST (default 0.0.0.0), CFPB_SERVE_PORT (8000), CFPB_PUBLIC_URL (default
http://localhost:<port>; textual-serve otherwise builds it from the bind host, and http://0.0.0.0:8000
is not a usable browser address).
"""
import os

from textual_serve.server import Server

port = int(os.environ.get("CFPB_SERVE_PORT", "8000"))
Server(
    "python /app/main.py",
    host=os.environ.get("CFPB_SERVE_HOST", "0.0.0.0"),
    port=port,
    title="CFPB complaint search (HyDE + BM25)",
    public_url=os.environ.get("CFPB_PUBLIC_URL", f"http://localhost:{port}"),
).serve()
