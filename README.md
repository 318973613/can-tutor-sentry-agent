# Embedded CAN Tutor — Sentry Agent Tracing demo

A small embedded-systems tutor agent (CAN bus bit timing, termination checks)
instrumented by hand with Sentry Agent Tracing `gen_ai.*` spans:
`invoke_agent` with `execute_tool` and `chat` sibling spans, token usage and
conversation id attached.

Tools are local deterministic functions; model calls go to any
OpenAI-compatible endpoint.

## Run

```bash
pip install -r requirements.txt
SENTRY_DSN=<your dsn> LLM_API_KEY=<key> python3 agent.py
```

Env: `LLM_BASE_URL` (default `https://api.dl.new/v1`), `LLM_MODEL`
(default `deepseek/deepseek-v4.1-flash-1214`), `LLM_API_KEY`, `SENTRY_DSN`.
Without a DSN, spans print locally. Set `AGENT_V1_PLAN=1` to reproduce the
old v1 flow (an extra plan call per question) that tracing exposed.
