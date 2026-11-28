import json
from dataclasses import dataclass


API_OPENAI = "openai"
API_ANTHROPIC = "anthropic"


@dataclass(frozen=True)
class Delta:
    """Represents a single SSE delta with a kind and optional text content."""
    kind: str
    text: str | None = None


class ApiAdapter:
    """Base adapter for parsing SSE events into Delta objects."""

    def __init__(self, api: str):
        self.api = api

    def parse_data(self, event: str, data: str) -> Delta | None:
        """
        Parse an SSE event and data payload into a Delta.

        Args:
            event: The SSE event name (empty string for OpenAI).
            data: The raw payload string after 'data:'.

        Returns:
            A Delta object or None if the data should be ignored.
        """
        raise NotImplementedError


class OpenAIAdapter(ApiAdapter):
    """Adapter for parsing OpenAI SSE events."""

    def __init__(self):
        super().__init__(API_OPENAI)

    def parse_data(self, event: str, data: str) -> Delta | None:
        # Handle [DONE] sentinel
        if data == "[DONE]":
            return None

        # Try to parse JSON
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, ValueError):
            return None

        # Extract choices list
        choices = payload.get("choices", [])

        # If no choices, check for usage-only chunk
        if not choices:
            if "usage" in payload:
                return Delta("other")
            return None

        # Get the first choice's delta
        delta = choices[0].get("delta", {})

        # Check for reasoning_content or reasoning (e.g. DeepSeek / OpenAI-compatible gateways)
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            return Delta("reasoning", reasoning)

        # Check for non-empty content
        content = delta.get("content")
        if content:
            return Delta("content", content)

        # Check for tool_calls
        if delta.get("tool_calls"):
            return Delta("tool")

        # Anything else is other
        return Delta("other")


class AnthropicAdapter(ApiAdapter):
    """Adapter for parsing Anthropic SSE events."""

    def __init__(self):
        super().__init__(API_ANTHROPIC)

    def parse_data(self, event: str, data: str) -> Delta | None:
        # Try to parse JSON
        try:
            payload = json.loads(data)
        except (json.JSONDecodeError, ValueError):
            return None

        # Only process content_block_delta events
        if event != "content_block_delta":
            return Delta("other")

        # Extract the delta type
        delta = payload.get("delta", {})
        delta_type = delta.get("type")

        # Handle thinking_delta
        if delta_type == "thinking_delta":
            return Delta("reasoning", delta.get("thinking"))

        # Handle text_delta
        if delta_type == "text_delta":
            return Delta("content", delta.get("text"))

        # Handle input_json_delta (tool use)
        if delta_type == "input_json_delta":
            return Delta("tool")

        # Anything else is other
        return Delta("other")


def make_adapter(api: str) -> ApiAdapter:
    """
    Factory function to create the appropriate adapter for the given API.

    Args:
        api: Either API_OPENAI or API_ANTHROPIC.

    Returns:
        An ApiAdapter instance for the specified API.

    Raises:
        ValueError: If the API is not recognized.
    """
    if api == API_OPENAI:
        return OpenAIAdapter()
    elif api == API_ANTHROPIC:
        return AnthropicAdapter()
    else:
        raise ValueError(f"Unknown API: {api}")
