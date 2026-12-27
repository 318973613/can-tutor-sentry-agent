#!/usr/bin/env python3
"""Embedded-tutor agent instrumented with Sentry Agent Tracing.

Model calls go to any OpenAI-compatible endpoint (env LLM_BASE_URL,
LLM_API_KEY, LLM_MODEL). Tools are local deterministic functions.
Manual gen_ai.* spans: invoke_agent > chat / execute_tool siblings.
Without SENTRY_DSN, spans are printed locally so the loop is testable.
"""
import json, os, time, urllib.request, uuid

try:
    import sentry_sdk
except ImportError:
    sentry_sdk = None

AGENT = "embedded-tutor"
LOCAL_SPANS = []

def init_sentry():
    dsn = os.getenv("SENTRY_DSN")
    if dsn and sentry_sdk:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0,
                        send_default_pii=False)
        return True
    return False

class Span:
    def __init__(self, op, name, attrs):
        self.op, self.name, self.attrs = op, name, dict(attrs)
        self.t0 = None
    def __enter__(self):
        self.t0 = time.time()
        if sentry_sdk and os.getenv("SENTRY_DSN"):
            self._cm = sentry_sdk.start_span(op=self.op, name=self.name)
            self.span = self._cm.__enter__()
            for k, v in self.attrs.items():
                self._push(k, v)
        return self
    def _push(self, k, v):
        # gen_ai.* must land as span attributes for the AI Agents view;
        # set_data alone may not surface there. Set both when available.
        if hasattr(self.span, "set_attribute"):
            self.span.set_attribute(k, v)
        self.span.set_data(k, v)
    def set(self, k, v):
        self.attrs[k] = v
        if hasattr(self, "span"):
            self._push(k, v)
    def __exit__(self, *exc):
        ms = round((time.time() - self.t0) * 1000, 1)
        self.attrs["duration_ms"] = ms
        if exc[0]:
            self.attrs["error.type"] = exc[0].__name__
        LOCAL_SPANS.append({"op": self.op, "name": self.name, **self.attrs})
        if hasattr(self, "_cm"):
            self._cm.__exit__(*exc)
        return False

# ---- tools (deterministic, embedded-domain) ----
def tool_can_bit_timing(clock_hz: int, bitrate: int) -> dict:
    """Pick prescaler/TQ so total TQ in 8..25 and sample point ~75-87.5%."""
    best = None
    for prescaler in range(1, 65):
        tq_total = clock_hz / (prescaler * bitrate)
        if tq_total == int(tq_total) and 8 <= tq_total <= 25:
            tq_total = int(tq_total)
            tseg1 = round(tq_total * 0.8) - 1  # minus SYNC_SEG
            tseg2 = tq_total - 1 - tseg1
            if tseg2 >= 1:
                best = {"prescaler": prescaler, "tq_total": tq_total,
                        "tseg1": tseg1, "tseg2": tseg2,
                        "sample_point_pct": round((1 + tseg1) / tq_total * 100, 1)}
                break
    return best or {"error": "no exact timing; try another clock"}

def tool_termination_check(measured_ohms: float) -> dict:
    if 55 <= measured_ohms <= 65:
        verdict = "OK: two 120 ohm terminators in parallel"
    elif 110 <= measured_ohms <= 130:
        verdict = "Only one terminator present; add the second 120 ohm"
    elif measured_ohms < 10:
        verdict = "Short between CAN_H and CAN_L"
    else:
        verdict = "Abnormal: check wiring, extra terminators, or stub length"
    return {"measured_ohms": measured_ohms, "verdict": verdict}

TOOLS = {"can_bit_timing": tool_can_bit_timing,
         "termination_check": tool_termination_check}

# ---- model call ----
def call_model(messages, model):
    base = os.getenv("LLM_BASE_URL", "https://api.dl.new/v1")
    key = os.getenv("LLM_API_KEY", "")
    if not key:  # offline stub: deterministic, clearly labelled in span
        text = messages[-1]["content"]
        return (f"[offline stub] Based on the tool result, here is the "
                f"explanation for: {text[:80]}"), 42, 28, True
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": messages}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    usage = data.get("usage", {})
    return (data["choices"][0]["message"]["content"],
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0), False)

def run(question: str, tool_name: str, tool_args: dict) -> str:
    model = os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash-1214")
    conv = uuid.uuid4().hex[:12]
    with Span("gen_ai.invoke_agent", f"invoke_agent {AGENT}",
              {"gen_ai.operation.name": "invoke_agent",
               "gen_ai.agent.name": AGENT,
               "gen_ai.conversation.id": conv}) as agent:
        # v1 (AGENT_V1_PLAN=1) makes a separate "plan" chat call whose
        # output is never read -- kept behind a flag so the before/after
        # traces in the write-up can both be reproduced live.
        plan_tokens = 0
        if os.getenv("AGENT_V1_PLAN") == "1":
            with Span("gen_ai.chat", f"chat {model}",
                      {"gen_ai.operation.name": "chat",
                       "gen_ai.provider.name": "openai-compatible",
                       "gen_ai.request.model": model,
                       "gen_ai.conversation.id": conv,
                       "agent.step": "plan-unused"}) as plan:
                _, pin, pout, pstub = call_model(
                    [{"role": "user", "content":
                      f"Plan how to answer: {question}"}], model)
                plan.set("gen_ai.usage.input_tokens", pin)
                plan.set("gen_ai.usage.output_tokens", pout)
                plan.set("offline_stub", pstub)
                plan_tokens = pin + pout
        # tool call (sibling of chat, not nested inside it)
        with Span("gen_ai.execute_tool", f"execute_tool {tool_name}",
                  {"gen_ai.operation.name": "execute_tool",
                   "gen_ai.tool.name": tool_name,
                   "gen_ai.conversation.id": conv}) as tool:
            result = TOOLS[tool_name](**tool_args)
            tool.set("tool.result", json.dumps(result))
        # 2nd model call: explain
        with Span("gen_ai.chat", f"chat {model}",
                  {"gen_ai.operation.name": "chat",
                   "gen_ai.provider.name": "openai-compatible",
                   "gen_ai.request.model": model,
                   "gen_ai.conversation.id": conv}) as chat:
            answer, tin, tout, stub = call_model(
                [{"role": "user", "content":
                  f"Question: {question}\nTool result: {json.dumps(result)}\n"
                  "Explain for an embedded beginner in 3 sentences."}],
                model)
            chat.set("gen_ai.usage.input_tokens", tin)
            chat.set("gen_ai.usage.output_tokens", tout)
            chat.set("offline_stub", stub)
        agent.set("gen_ai.usage.total_tokens", tin + tout + plan_tokens)
    return answer

if __name__ == "__main__":
    live = init_sentry()
    cases = [
        ("My STM32 CAN runs at 36 MHz APB1, I need 500 kbit/s. "
         "What prescaler and segments?", "can_bit_timing",
         {"clock_hz": 36_000_000, "bitrate": 500_000}),
        ("I measure 120 ohms between CAN_H and CAN_L with power off. "
         "Is my bus terminated correctly?", "termination_check",
         {"measured_ohms": 120}),
        ("Bus-off keeps happening and resistance reads 60 ohms. "
         "What else should I check?", "termination_check",
         {"measured_ohms": 60}),
    ]
    for q, t, a in cases:
        print("Q:", q)
        print("A:", run(q, t, a), "\n")
    if live:
        sentry_sdk.flush(timeout=10)
        print("Traces sent to Sentry.")
    else:
        print("No SENTRY_DSN: local spans only")
        print(json.dumps(LOCAL_SPANS, indent=1))
