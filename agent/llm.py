"""LLM adapter. The graph only talks to `respond()`, so the model provider can be swapped
(or replaced by a scripted fake in tests) without touching the agent logic.

Messages are plain dicts so LangGraph can checkpoint them:
  {"role": "user",  "text": "..."}
  {"role": "model", "text": "...", "tool_calls": [{"id", "name", "args"}], "raw": <provider content as JSON>}
  {"role": "tool",  "id": "...", "name": "...", "content": {...}}
"""
import time
import uuid

import config
import quota


class GeminiLLM:
    def __init__(self, api_key=None, model=None):
        from google import genai
        self.client = genai.Client(api_key=api_key or config.GEMINI_API_KEY)
        self.model = model or config.GEMINI_MODEL

    def _contents(self, messages):
        from google.genai import types
        contents, tool_parts = [], []

        def flush():
            if tool_parts:
                contents.append(types.Content(role="user", parts=list(tool_parts)))
                tool_parts.clear()

        for m in messages:
            if m["role"] == "tool":
                # only echo an id Gemini itself issued; an invented one can be rejected
                # built directly: Part.from_function_response() has no id argument in older SDKs
                fr = {"name": m["name"], "response": {"result": m["content"]}}
                if m.get("api_id"):
                    fr["id"] = m["api_id"]
                tool_parts.append(types.Part(function_response=types.FunctionResponse(**fr)))
                continue
            flush()
            if m["role"] == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=m["text"])]))
            elif m.get("raw") and m["raw"].get("parts"):
                # replay the model turn exactly as returned (keeps thought signatures for tool calling)
                contents.append(types.Content.model_validate(m["raw"]))
            elif m.get("text"):
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=m["text"])]))
            # a model turn with nothing in it is skipped: Gemini rejects empty turns
        flush()
        return contents

    def respond(self, system, messages, tools):
        from google.genai import types
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["parameters"]) for t in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        contents = self._contents(messages)
        for tries in range(2):                      # an empty answer gets one more chance
            resp = self._generate(contents, cfg)
            cand = resp.candidates[0] if resp.candidates else None
            content = cand.content if cand and cand.content else None
            parts = (content.parts or []) if content else []
            calls = [{"id": fc.id or f"call_{uuid.uuid4().hex[:8]}", "api_id": fc.id, "name": fc.name, "args": dict(fc.args or {})}
                     for fc in (resp.function_calls or [])]
            text = "".join(p.text for p in parts if p.text and not getattr(p, "thought", False)).strip()
            if calls or text:
                break
        if not calls and not text:
            # Gemini occasionally returns nothing after a tool result. Answer from the tool results
            # instead, and don't store the empty turn (sending it back would break the next request).
            return {"role": "model", "text": fallback_reply(messages), "tool_calls": [], "raw": None}
        content.role = "model"
        return {"role": "model", "text": text, "tool_calls": calls,
                "raw": content.model_dump(mode="json", exclude_none=True)}

    def _generate(self, contents, cfg):
        for attempt in range(3):
            try:
                return self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
            except Exception as e:
                if quota.is_quota(e):
                    if quota.is_daily(e) or attempt == 2:
                        raise
                    time.sleep(quota.retry_after(e, default=10))   # per-minute limit: wait, then retry
                    continue
                if getattr(e, "code", None) in (500, 503) and attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise


def fallback_reply(messages):
    """A short, grounded reply built from the latest tool results when the model says nothing."""
    for m in reversed(messages):
        if m["role"] == "user":
            break
        if m["role"] != "tool" or not isinstance(m.get("content"), dict):
            continue
        c = m["content"]
        if c.get("error"):
            return "That didn't work: " + c["error"]
        if c.get("cancelled"):
            return "OK, I didn't save anything."
        if c.get("created"):
            return f"Saved {c.get('photos')} photos as “{c.get('name')}”."
        if "groups" in c:
            return f"I found {c['groups']} groups of near-duplicate photos."
        if "count" in c:
            n = c["count"]
            return "I couldn't find any matching photos." if n == 0 else f"I found {n} photo{'s' if n != 1 else ''}."
        return "Here's what I found."
    return "Sorry, I didn't get a response. Could you try rephrasing?"


def make_llm():
    return GeminiLLM() if config.LLM_ENABLED else None
