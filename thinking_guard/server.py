import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

from thinking_guard.detector import GuardConfig
from thinking_guard.runner import run_guarded_completion


def _load_upstreams() -> dict[str, tuple[str, str]]:
    raw = os.environ.get("THINKING_GUARD_UPSTREAMS")
    if raw:
        parsed = json.loads(raw)
        return {k: (v[0], v[1]) for k, v in parsed.items()}
    return {
        "/openai/": ("https://api.openai.com", "openai"),
        "/anthropic/": ("https://api.anthropic.com", "anthropic"),
        "/cjk/": ("http://127.0.0.1:18789", "openai"),
    }


# UPSTREAMS maps path prefix (ending in /) to (base_url, api)
# base_url has NO version segment
UPSTREAMS: dict[str, tuple[str, str]] = _load_upstreams()

# Upstream read timeout in seconds (must match or exceed runner's stall_seconds)
UPSTREAM_TIMEOUT = 90.0


def _upstream_iter(url: str, headers: dict, body: bytes | None, *, stream: bool) -> tuple[int, dict, Iterator[bytes]]:
    """
    Make an HTTP request using urllib.request with no proxy.
    
    Args:
        url: Target URL
        headers: Request headers
        body: Request body (None for GET)
        stream: If True, yield raw bytes lines; if False, return body as single chunk
        
    Returns:
        Tuple of (status_code, response_headers_dict, iterator_of_bytes)
    """
    # Build request
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
    
    # Use ProxyHandler({}) to bypass proxies
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    
    resp = opener.open(req, timeout=UPSTREAM_TIMEOUT)
    
    # Extract status and headers
    status = resp.status
    resp_headers = dict(resp.headers.items())
    
    if stream:
        # Streaming: return a generator that closes the response in finally
        def _stream_lines():
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    yield line
            finally:
                resp.close()
        
        return status, resp_headers, _stream_lines()
    else:
        # Buffered: read the entire body, close, and return
        try:
            data = resp.read()
        finally:
            resp.close()
        
        def _single_chunk():
            yield data
        
        return status, resp_headers, _single_chunk()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    
    def log_message(self, format, *args):
        # Suppress default logging
        pass
    
    def _route(self) -> tuple[str, str, str] | None:
        """
        Find the upstream for the request path.
        
        Returns:
            (base_url, api, remainder) or None if no match
        """
        # Find longest matching prefix
        matched_prefix = None
        for prefix in UPSTREAMS:
            if self.path.startswith(prefix):
                if matched_prefix is None or len(prefix) > len(matched_prefix):
                    matched_prefix = prefix
        
        if matched_prefix is None:
            return None
        
        base_url, api = UPSTREAMS[matched_prefix]
        remainder = self.path[len(matched_prefix):]
        return base_url, api, remainder
    
    def _forward_headers(self) -> dict[str, str]:
        """Build forwarded headers, excluding hop-by-hop ones."""
        # Hop-by-hop headers to exclude (lowercase)
        hop_by_hop = {
            "host", "content-length", "connection", 
            "accept-encoding", "transfer-encoding"
        }
        
        forwarded = {}
        for key, value in self.headers.items():
            if key.lower() not in hop_by_hop:
                forwarded[key] = value
        
        return forwarded
    
    def do_GET(self):
        """Handle GET requests (buffered forwarding)."""
        route = self._route()
        if route is None:
            self.send_error(404, "No upstream found")
            return
        
        base_url, api, remainder = route
        
        # Build target URL
        target_url = base_url.rstrip("/") + "/" + remainder.lstrip("/")
        
        # Forward headers
        headers = self._forward_headers()
        
        # Make request
        try:
            status, resp_headers, it = _upstream_iter(target_url, headers, None, stream=False)
            body = next(it)
            
            # Send response with upstream Content-Type
            self.send_response(status)
            self.send_header("Content-Type", resp_headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as e:
            self.send_error(502, f"Upstream error: {e}")
    
    def do_POST(self):
        """Handle POST requests (buffered or streaming based on stream flag)."""
        route = self._route()
        if route is None:
            self.send_error(404, "No upstream found")
            return
        
        base_url, api, remainder = route
        
        # Build target URL
        target_url = base_url.rstrip("/") + "/" + remainder.lstrip("/")
        
        # Read request body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        
        # Parse to check stream flag
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            payload = {}
        
        is_streaming = payload.get("stream", False)
        
        # Forward headers
        headers = self._forward_headers()
        
        if not is_streaming:
            # Buffered forwarding
            try:
                status, resp_headers, it = _upstream_iter(target_url, headers, body, stream=False)
                resp_body = next(it)
                
                # Send response with upstream Content-Type
                self.send_response(status)
                self.send_header("Content-Type", resp_headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            except Exception as e:
                self.send_error(502, f"Upstream error: {e}")
        else:
            # Streaming with guard
            # We need to send response headers before calling run_guarded_completion,
            # but we don't know the upstream Content-Type until the first request.
            # Solution: make a probe request to get headers, then use that Content-Type.
            try:
                # Probe the upstream to get Content-Type
                probe_status, probe_headers, probe_iter = _upstream_iter(target_url, headers, body, stream=True)
                
                # Send response headers with upstream Content-Type
                self.send_response(probe_status)
                self.send_header("Content-Type", probe_headers.get("Content-Type", "text/event-stream"))
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                
                # Create emit function for chunked encoding
                def emit(data: bytes):
                    # Write as one chunk: <hex len>\r\n<data>\r\n
                    chunk_size = hex(len(data))[2:].encode("ascii")
                    self.wfile.write(chunk_size + b"\r\n" + data + b"\r\n")
                
                # Track if this is the first call to upstream
                first_call = [True]
                
                # Create upstream function
                def upstream(pl: dict) -> Iterator[bytes]:
                    # First call: return the probe iterator (already open)
                    if first_call[0]:
                        first_call[0] = False
                        return probe_iter
                    # Subsequent calls: make fresh requests
                    new_body = json.dumps(pl).encode("utf-8")
                    _, _, it = _upstream_iter(target_url, headers, new_body, stream=True)
                    return it
                
                # Run guarded completion
                config = GuardConfig()
                run_guarded_completion(payload, api, upstream, emit, config)
                
                # End chunked encoding
                self.wfile.write(b"0\r\n\r\n")
                
            except Exception as e:
                # If we haven't sent headers yet, send error
                # Otherwise, the connection is likely broken
                try:
                    self.send_error(502, f"Upstream error: {e}")
                except:
                    pass


def build_server(host: str, port: int) -> ThreadingHTTPServer:
    """Build and return a ThreadingHTTPServer."""
    return ThreadingHTTPServer((host, port), Handler)
