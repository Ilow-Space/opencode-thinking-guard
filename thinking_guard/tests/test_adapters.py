import json
import unittest
from thinking_guard.adapters import API_ANTHROPIC, API_OPENAI, make_adapter


class TestOpenAI(unittest.TestCase):
    def setUp(self):
        self.a = make_adapter(API_OPENAI)

    def test_reasoning_delta(self):
        d = self.a.parse_data("", json.dumps({"choices": [{"delta": {"reasoning_content": "hmm"}}]}))
        self.assertEqual((d.kind, d.text), ("reasoning", "hmm"))

    def test_reasoning_field_with_empty_content(self):
        d = self.a.parse_data("", json.dumps({"choices": [{"delta": {"content": "", "role": "assistant", "reasoning": "hmm"}}]}))
        self.assertEqual((d.kind, d.text), ("reasoning", "hmm"))

    def test_content_delta(self):
        d = self.a.parse_data("", json.dumps({"choices": [{"delta": {"content": "hi"}}]}))
        self.assertEqual((d.kind, d.text), ("content", "hi"))

    def test_tool_call_delta(self):
        d = self.a.parse_data("", json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}))
        self.assertEqual(d.kind, "tool")

    def test_done_and_garbage(self):
        self.assertIsNone(self.a.parse_data("", "[DONE]"))
        self.assertIsNone(self.a.parse_data("", "not json"))

    def test_usage_only_chunk_is_other(self):
        d = self.a.parse_data("", json.dumps({"choices": [], "usage": {"total_tokens": 5}}))
        self.assertEqual(d.kind, "other")


class TestAnthropic(unittest.TestCase):
    def setUp(self):
        self.a = make_adapter(API_ANTHROPIC)

    def test_thinking_delta(self):
        d = self.a.parse_data("content_block_delta", json.dumps(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}))
        self.assertEqual((d.kind, d.text), ("reasoning", "hmm"))

    def test_text_delta(self):
        d = self.a.parse_data("content_block_delta", json.dumps(
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hi"}}))
        self.assertEqual((d.kind, d.text), ("content", "hi"))

    def test_tool_use_input_delta(self):
        d = self.a.parse_data("content_block_delta", json.dumps(
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{}"}}))
        self.assertEqual(d.kind, "tool")

    def test_message_start_is_other(self):
        d = self.a.parse_data("message_start", json.dumps({"type": "message_start", "message": {}}))
        self.assertEqual(d.kind, "other")


if __name__ == "__main__":
    unittest.main()
