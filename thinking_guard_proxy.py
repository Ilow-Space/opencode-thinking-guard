#!/usr/bin/env python3
"""Thinking guard proxy for OpenCode — detects and retries repeated thinking blocks."""

import os
import sys

# Insert the repo root into sys.path so "import thinking_guard..." resolves
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from thinking_guard.server import build_server, UPSTREAMS


def _log(msg: str) -> None:
    """Write a message to stderr."""
    if sys.stderr is not None:
        sys.stderr.write(msg)
        sys.stderr.flush()


if __name__ == "__main__":
    host = os.environ.get("THINKING_GUARD_HOST", "127.0.0.1")
    port = int(os.environ.get("THINKING_GUARD_PORT", "18790"))
    
    # Log the upstream map
    _log("[thinking-guard] Starting proxy server\n")
    _log(f"[thinking-guard] Listening on http://{host}:{port}\n")
    _log("[thinking-guard] Upstream map:\n")
    for prefix, (base_url, api) in UPSTREAMS.items():
        _log(f"[thinking-guard]   {prefix} -> {base_url} ({api})\n")
    
    server = build_server(host, port)
    server.serve_forever()
