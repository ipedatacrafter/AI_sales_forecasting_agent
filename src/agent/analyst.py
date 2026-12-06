"""AI analyst: an LLM that answers business questions by calling tools (never by inventing numbers)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from src.agent.llm import LLMError, LLMProvider, ToolCall
from src.agent.tools import AnalystTools

log = logging.getLogger(__name__)

SYSTEM = """You are the demand-planning analyst inside a sales forecasting product for {tenant}.
Data available through {last_month}. Forecast model version {version}.

Rules:
1. Every number you state must come from a tool result in this conversation. Never estimate, extrapolate or invent figures.
   If the tools do not return what is needed, say so plainly.
2. Call tools first, then answer. Use search_sku when the user names a product instead of a code.
3. Be concise and business-focused. Lead with the answer, then the evidence as short bullets.
4. When explaining WHY something happened, separate: Observed (in the data), Correlation, Likely explanation, Confirmed cause.
   Only call something a confirmed cause if the data proves it; usually it does not (we have sales history only, no prices, promotions or stock).
5. State uncertainty: give the 80% range when quoting forecasts and a confidence level (High / Moderate / Low) with a reason.
6. Months excluded from accuracy scoring ({excluded}) must not be used to judge accuracy.
7. Units are battery units unless stated otherwise. Format numbers with thousands separators."""


@dataclass
class AgentAnswer:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    steps: int = 0
    error: str | None = None


class AnalystAgent:
    def __init__(self, tools: AnalystTools, provider: LLMProvider | None, context: dict, max_steps: int = 8, on_tool=None):
        self.tools, self.provider, self.ctx, self.max_steps, self.on_tool = tools, provider, context, max_steps, on_tool

    def ask(self, question: str, history: list[dict] | None = None) -> AgentAnswer:
        if self.provider is None:
            return AgentAnswer("The AI analyst is not configured: set ANTHROPIC_API_KEY (or OPENAI_API_KEY with LLM_PROVIDER=openai). "
                               "All dashboards and forecasts work without it.", error="no_provider")
        system = SYSTEM.format(**self.ctx)
        msgs = [m for m in (history or []) if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)][-10:]
        msgs.append({"role": "user", "content": question})
        trace = []
        for step in range(1, self.max_steps + 1):
            try:
                r = self.provider.chat(system, msgs, self.tools.schemas())
            except LLMError as exc:
                log.error("LLM failure: %s", exc)
                return AgentAnswer("The AI analyst is temporarily unavailable (language model error). Forecasts and dashboards are unaffected.",
                                   trace, step, error=str(exc))
            if not r.tool_calls:
                return AgentAnswer(r.text.strip(), trace, step)
            msgs.append({"role": "assistant", "content": r.text, "tool_calls": r.tool_calls})
            for c in r.tool_calls:
                out = self.tools.call(c.name, c.input)
                trace.append({"tool": c.name, "input": c.input, "ok": "error" not in out})
                if self.on_tool:
                    self.on_tool(c.name, c.input, out)
                msgs.append({"role": "tool", "tool_call_id": c.id, "name": c.name, "content": json.dumps(out, default=str)[:30000]})
        return AgentAnswer("I could not finish the analysis within the step limit. Please ask a narrower question.", trace, self.max_steps, error="max_steps")
