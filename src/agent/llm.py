"""LLM providers behind one small interface, so the provider can be swapped (Anthropic, OpenAI, or a scripted
provider for tests/offline demos). Messages use a neutral format:
  {"role": "user"|"assistant", "content": str}            plain turns
  {"role": "assistant", "content": str, "tool_calls": [...]} assistant asking for tools
  {"role": "tool", "tool_call_id": id, "name": n, "content": json_str}
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMError(RuntimeError):
    pass


class LLMProvider:
    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:  # pragma: no cover - interface
        raise NotImplementedError


class AnthropicProvider(LLMProvider):
    def __init__(self, model: str, api_key: str | None = None, max_tokens: int = 1500):
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        import anthropic
        self.client, self.model, self.max_tokens = anthropic.Anthropic(api_key=key), model, max_tokens

    def chat(self, system, messages, tools):
        msgs = []
        for m in messages:
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                content = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + \
                          [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in m["tool_calls"]]
                msgs.append({"role": "assistant", "content": content})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        try:
            r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, messages=msgs,
                                            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools])
        except Exception as exc:
            raise LLMError(f"Anthropic API error: {exc}") from exc
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"]
        return LLMResponse(text, calls)


class OpenAIProvider(LLMProvider):
    """OpenAI-compatible chat completions endpoint (OpenAI, Azure OpenAI, or a local server) via HTTP."""
    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None):
        self.key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.key:
            raise LLMError("OPENAI_API_KEY is not set")
        self.model, self.url = model, (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/") + "/chat/completions"

    def chat(self, system, messages, tools):
        import httpx
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content") or None,
                             "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.input)}} for c in m["tool_calls"]]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.model, "messages": msgs, "tools": [{"type": "function", "function": t} for t in tools]}
        try:
            r = httpx.post(self.url, json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=60); r.raise_for_status()
        except Exception as exc:
            raise LLMError(f"OpenAI API error: {exc}") from exc
        msg = r.json()["choices"][0]["message"]
        calls = [ToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")) for c in msg.get("tool_calls") or []]
        return LLMResponse(msg.get("content") or "", calls)


class ScriptedProvider(LLMProvider):
    """Deterministic provider for tests: a function decides the next response from the conversation so far."""
    def __init__(self, script: Callable[[list[dict]], LLMResponse]):
        self.script, self.calls = script, 0

    def chat(self, system, messages, tools):
        self.calls += 1
        return self.script(messages)


def make_provider(name: str, model: str) -> LLMProvider:
    name = (name or "anthropic").lower()
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "openai":
        return OpenAIProvider(model)
    raise LLMError(f"unknown LLM provider '{name}'")
