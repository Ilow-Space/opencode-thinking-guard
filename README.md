# opencode-thinking-guard

Local reverse proxy for OpenCode (and other OpenAI/Anthropic SSE clients) that detects reasoning/thinking loops and stalls in real time, interrupts the stuck stream, and automatically retries with a system guard nudge.

## Features

- **Multi-pattern loop detection** (`LoopDetector`):
  - Consecutive repeated thoughts (`A -> A -> A`)
  - 2-step cycles (`A -> B -> A -> B -> A -> B`)
  - Sliding-window repeats across recent thought blocks
  - Unsegmented repetition without `\n\n` breaks
- **Stall watchdog** (`StallClock`): aborts and retries if reasoning stalls past `stall_seconds` (default `90s`).
- **OpenAI & Anthropic SSE support**: handles `reasoning_content` / `reasoning` deltas (OpenAI-compatible) and `thinking_delta` blocks (Anthropic Messages, with content-block index rewriting on retry).
- **Zero external dependencies**: pure Python stdlib (`http.server`, `urllib.request`).

## Installation

Requires Python 3.10+ (no external dependencies).

```bash
git clone https://github.com/Ilow-Space/opencode-thinking-guard.git
cd opencode-thinking-guard
python thinking_guard_proxy.py
```

## Usage

By default, listens on `http://127.0.0.1:18790` with prefix routing:

| Prefix | Default Upstream | API |
| --- | --- | --- |
| `/openai/` | `https://api.openai.com` | `openai` |
| `/anthropic/` | `https://api.anthropic.com` | `anthropic` |
| `/cjk/` | `http://127.0.0.1:18789` | `openai` |

Point your OpenCode provider `baseURL` in `~/.config/opencode/opencode.json` to the proxy:

```json
"settings": {
  "baseURL": "http://127.0.0.1:18790/openai/v1"
}
```

### Environment Variables

- `THINKING_GUARD_HOST` (default: `127.0.0.1`)
- `THINKING_GUARD_PORT` (default: `18790`)
- `THINKING_GUARD_UPSTREAMS` — optional JSON map of prefix to `[base_url, api]`, e.g.:
  `{"/sf/": ["http://127.0.0.1:18789", "openai"]}`

## Tests

```bash
python -m unittest discover -s thinking_guard/tests
```
