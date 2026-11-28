import json
import unittest
from thinking_guard.detector import GuardConfig
from thinking_guard.runner import run_guarded_completion


def _ev(name, obj):
    return [f"event: {name}\n".encode(), f"data: {json.dumps(obj)}\n".encode(), b"\n"]


def _start():
    return _ev("message_start", {"type": "message_start", "message": {}})


def _block_start(idx, block_type):
    return _ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": block_type}})


def _think(t, idx=0):
    return _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": t}})


def _text(t, idx=0):
    return _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": t}})


class TestAnthropicRunner(unittest.TestCase):
    def test_healthy_passthrough(self):
        out = []
        lines = _start() + _block_start(0, "thinking") + _think("once\n\n") + _ev("message_stop", {"type": "message_stop"})

        def upstream(payload):
            return iter(lines)

        run_guarded_completion({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "anthropic", upstream, out.append, GuardConfig())
        self.assertEqual(b"".join(out), b"".join(lines))

    def test_loop_closes_block_and_reframes_retry(self):
        out, payloads = [], []
        thought = "I must verify the schema very carefully.\n\n"
        attempt1 = _start() + _block_start(0, "thinking") + _think(thought) * 3
        retry = _start() + _block_start(0, "text") + _text("answer") + _ev("message_stop", {"type": "message_stop"})

        def upstream(payload):
            payloads.append(payload)
            return iter(attempt1 if len(payloads) == 1 else retry)

        run_guarded_completion({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "anthropic", upstream, out.append, GuardConfig(repeat_threshold=3))
        blob = b"".join(out)
        # the marker text block is emitted at index 1 (detectable), and the
        # retry's own blocks are shifted to index >= 2 under attempt 1's message
        self.assertIn(b'"index": 1', blob)
        # exactly one message_start in the whole client stream (attempt 1's)
        self.assertEqual(blob.count(b"event: message_start"), 1)
        self.assertIn(b"[thinking-guard", blob)
        self.assertIn(b"answer", blob)


if __name__ == "__main__":
    unittest.main()
