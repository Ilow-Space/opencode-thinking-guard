import json
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from thinking_guard import server


class _FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"data":[{"id":"m"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n) or b"{}")
        # first attempt (1 message) loops 3x; retry (2+ messages) answers
        if len(payload.get("messages", [])) <= 1:
            lines = [f"data: {json.dumps({'choices':[{'delta':{'reasoning_content':'verify the schema very carefully.\n\n'}}]})}\n".encode()] * 3
        else:
            lines = [f"data: {json.dumps({'choices':[{'delta':{'content':'ok'}}]})}\n".encode()]
        body = b"".join(lines) + b"data: [DONE]\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestServer(unittest.TestCase):
    def _serve(self):
        up = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        server.UPSTREAMS["/test/"] = (f"http://127.0.0.1:{up.server_address[1]}", "openai")
        srv = server.build_server("127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return up, srv

    def test_models_get_is_forwarded(self):
        up, srv = self._serve()
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/test/v1/models")
            self.assertEqual(r.status, 200)
            self.assertIn(b"data", r.read())
        finally:
            srv.shutdown(); up.shutdown()

    def test_streamed_completion_retries_after_loop(self):
        up, srv = self._serve()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.server_address[1]}/test/v1/chat/completions",
                data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            body = urllib.request.urlopen(req).read()
            self.assertIn(b"[thinking-guard", body)
            self.assertIn(b"ok", body)
        finally:
            srv.shutdown(); up.shutdown()

    def test_get_relays_upstream_content_type(self):
        """Verify GET responses use upstream's Content-Type (application/json)."""
        up, srv = self._serve()
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/test/v1/models")
            self.assertEqual(r.getheader("Content-Type"), "application/json")
        finally:
            srv.shutdown(); up.shutdown()

    def test_streamed_post_relays_upstream_content_type(self):
        """Verify streaming POST responses use upstream's Content-Type (text/event-stream)."""
        up, srv = self._serve()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.server_address[1]}/test/v1/chat/completions",
                data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            r = urllib.request.urlopen(req)
            self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        finally:
            srv.shutdown(); up.shutdown()


    def test_handler_uses_http_1_1(self):
        """Verify Handler uses HTTP/1.1 protocol version."""
        self.assertEqual(server.Handler.protocol_version, "HTTP/1.1")


if __name__ == "__main__":
    unittest.main()
