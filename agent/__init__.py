"""AgentService: the one object the web app talks to.

    chat(session_id, text)        -> run the graph for one user message
    resume(session_id, approved)  -> answer a pending approval
    history(session_id)           -> messages to redraw the chat after a reload
"""
import threading

from langgraph.types import Command

import config
from agent.graph import build_graph, make_checkpointer
from agent.llm import make_llm
from agent.tools import ToolContext, run_tool


class AgentService:
    def __init__(self, library, llm=None, checkpointer=None):
        self.library = library
        self.llm = llm if llm is not None else make_llm()
        self.enabled = self.llm is not None
        self.graph = build_graph(library, self.llm, checkpointer or make_checkpointer()) if self.enabled else None
        self._locks, self._locks_guard = {}, threading.Lock()

    def _lock(self, sid):
        with self._locks_guard:
            return self._locks.setdefault(sid, threading.Lock())

    @staticmethod
    def _cfg(sid):
        return {"configurable": {"thread_id": sid}, "recursion_limit": 4 * config.AGENT_MAX_STEPS + 10}

    def _pending_interrupt(self, sid):
        snap = self.graph.get_state(self._cfg(sid))
        interrupts = getattr(snap, "interrupts", None)
        if interrupts is None:   # older LangGraph versions keep interrupts on the tasks
            interrupts = [i for t in (snap.tasks or []) for i in (t.interrupts or [])]
        return interrupts[0].value if interrupts else None

    def _result(self, sid, start_len):
        state = self.graph.get_state(self._cfg(sid)).values
        new = state.get("messages", [])[start_len:]
        reply = next((m.get("text") for m in reversed(new) if m["role"] == "model" and m.get("text")), "")
        tools_used = [m["name"] for m in new if m["role"] == "tool"]
        errors = [m["content"]["error"] for m in new if m["role"] == "tool" and isinstance(m["content"], dict)
                  and m["content"].get("error")]
        return {"reply": reply, "photos": state.get("shown") or [], "approval": self._pending_interrupt(sid),
                "tools_used": tools_used, "errors": errors, "llm": True}

    def chat(self, sid, text):
        if not self.enabled:
            return self._fallback(sid, text)
        with self._lock(sid):
            cfg = self._cfg(sid)
            if self._pending_interrupt(sid) is not None:   # a new message while an approval waits = decline it
                self.graph.invoke(Command(resume={"approved": False}), cfg)
            start = len(self.graph.get_state(cfg).values.get("messages", []))
            self.graph.invoke({"messages": [{"role": "user", "text": text}], "shown": [], "steps": 0}, cfg)
            return self._result(sid, start)

    def resume(self, sid, approved):
        if not self.enabled:
            return {"reply": "", "photos": [], "approval": None, "llm": False}
        with self._lock(sid):
            cfg = self._cfg(sid)
            if self._pending_interrupt(sid) is None:
                return {"reply": "There is nothing waiting for approval.", "photos": [], "approval": None, "llm": True}
            start = len(self.graph.get_state(cfg).values.get("messages", []))
            self.graph.invoke(Command(resume={"approved": bool(approved)}), cfg)
            return self._result(sid, start)

    def history(self, sid):
        if not self.enabled:
            return {"messages": [], "photos": [], "approval": None}
        state = self.graph.get_state(self._cfg(sid)).values
        msgs = [{"role": "user" if m["role"] == "user" else "assistant", "text": m["text"]}
                for m in state.get("messages", []) if m["role"] in ("user", "model") and m.get("text")]
        return {"messages": msgs[-40:], "photos": state.get("shown") or [], "approval": self._pending_interrupt(sid)}

    def _fallback(self, sid, text):
        """No API key: still useful, it runs hybrid search on the message."""
        ctx = ToolContext(self.library, sid, [])
        payload, ids = run_tool(ctx, "search_photos", {"query": text, "limit": 24})
        return {"reply": "The AI assistant is off because GEMINI_API_KEY isn't set, so I ran a hybrid search "
                         f"for your words instead and found {len(ids or [])} photos. Add a key to .env to chat, "
                         "ask follow-ups and create albums.",
                "photos": ids or [], "approval": None, "tools_used": ["search_photos"], "errors": [], "llm": False}
