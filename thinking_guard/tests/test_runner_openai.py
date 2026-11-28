import json
import unittest
from thinking_guard.detector import GuardConfig
from thinking_guard.runner import run_guarded_completion


def _line(obj):
    return (f"data: {json.dumps(obj)}\n").encode()


def _reasoning(t):
    return _line({"choices": [{"delta": {"reasoning_content": t}}]})


def _content(t):
    return _line({"choices": [{"delta": {"content": t}}]})


class TestOpenAIRunner(unittest.TestCase):
    def test_healthy_stream_passes_through_and_no_retry(self):
        out, calls = [], []
        lines = [_reasoning("think once.\n\n "), _content("answer"), _line({"choices": [{"delta": {}, "finish_reason": "stop"}]}), b"data: [DONE]\n"]

        def upstream(payload):
            calls.append(payload)
            return iter(lines)

        run_guarded_completion({"model": "m", "messages": []}, "openai", upstream, out.append, GuardConfig())
        self.assertEqual(calls.__len__(), 1)
        self.assertEqual(b"".join(out), b"".join(lines))

    def test_loop_aborts_and_retries_with_nudge(self):
        out, payloads = [], []
        loop = _reasoning("I must verify the schema very carefully.\n\n")
        good = [_content("final answer"), _line({"choices": [{"delta": {}, "finish_reason": "stop"}]}), b"data: [DONE]\n"]

        def upstream(payload):
            payloads.append(payload)
            return iter([loop, loop, loop] if len(payloads) == 1 else good)

        run_guarded_completion({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "openai", upstream, out.append, GuardConfig(repeat_threshold=3))
        self.assertEqual(len(payloads), 2)
        self.assertIn("repeated", payloads[1]["messages"][-1]["content"].lower())
        blob = b"".join(out)
        self.assertIn(b"thinking-guard", blob)
        self.assertIn(b"final answer", blob)

    def test_tool_call_disarms_detection(self):
        out, calls = [], []
        loop = _reasoning("I must verify the schema very carefully.\n\n")
        lines = [loop, _line({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}), loop, loop, loop]

        def upstream(payload):
            calls.append(payload)
            return iter(lines)

        run_guarded_completion({"model": "m", "messages": []}, "openai", upstream, out.append, GuardConfig(repeat_threshold=3))
        self.assertEqual(len(calls), 1)  # never retried

    def test_forbidden_cjk_still_not_this_guard(self):
        # guard must not alter content bytes it does not detect on
        out, lines = [], [_content("Привет, всё хорошо."), b"data: [DONE]\n"]

        def upstream(payload):
            return iter(lines)

        run_guarded_completion({"model": "m", "messages": []}, "openai", upstream, out.append, GuardConfig())
        self.assertEqual(b"".join(out), b"".join(lines))

    def test_stall_after_content_does_not_cut(self):
        out, calls = [], []
        lines = [_content("answer"), b"data: [DONE]\n"]
        
        # Fake clock that advances past stall_seconds after content
        clock_time = [0.0]
        def fake_clock():
            return clock_time[0]
        
        def upstream(payload):
            calls.append(payload)
            # First line: t=0
            yield lines[0]
            # Advance past stall threshold (default 90s)
            clock_time[0] = 100.0
            # Second line: t=100
            yield lines[1]
        
        run_guarded_completion(
            {"model": "m", "messages": []}, 
            "openai", 
            upstream, 
            out.append, 
            GuardConfig(), 
            clock=fake_clock
        )
        
        # Should NOT retry (upstream called once)
        self.assertEqual(len(calls), 1)
        # Should NOT emit thinking-guard marker
        blob = b"".join(out)
        self.assertNotIn(b"thinking-guard", blob)
        # Should relay both lines
        self.assertIn(b"answer", blob)
        self.assertIn(b"[DONE]", blob)

    def test_timeout_triggers_retry(self):
        """Verify TimeoutError during upstream read triggers retry."""
        out, calls = [], []
        good_lines = [_content("recovered"), b"data: [DONE]\n"]
        
        def upstream(payload):
            calls.append(payload)
            if len(calls) == 1:
                # First attempt: raise TimeoutError on first next()
                def _timeout_iter():
                    raise TimeoutError("simulated stalled read")
                    yield  # unreachable
                return _timeout_iter()
            else:
                # Retry: return clean stream
                return iter(good_lines)
        
        run_guarded_completion(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, 
            "openai", 
            upstream, 
            out.append, 
            GuardConfig()
        )
        
        # Should retry (upstream called twice)
        self.assertEqual(len(calls), 2)
        # Should emit thinking-guard marker
        blob = b"".join(out)
        self.assertIn(b"thinking-guard", blob)
        # Should emit recovered content from retry
        self.assertIn(b"recovered", blob)


if __name__ == "__main__":
    unittest.main()
