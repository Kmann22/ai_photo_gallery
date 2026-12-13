"""The agent as a LangGraph state machine.

    START -> agent --(tool calls?)--> tools --(needs approval?)--> approval --> agent ... -> END
                 \\--(plain answer)--> END

  agent     Gemini reads the conversation and either answers or asks for tools.
  tools     runs the read-only tools and records the photos to show.
  approval  pauses the graph with interrupt() until the user approves or cancels a data-changing tool.

Conversation state (messages, last results) is checkpointed per session in SQLite,
so follow-up questions work across requests and server restarts.
"""
import datetime
import operator
import sqlite3
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

import config as settings
import db
from agent.tools import TOOLS, ToolContext, approval_summary, precheck, run_tool, schemas

SYSTEM_PROMPT = """You are the assistant inside a personal photo gallery app. You help the user find, understand
and organise their own photos by calling tools. Today is {today}.

Library: {photos} photos, {described} with AI descriptions. Years: {years}. Places: {places}.

How to work:
- Use tools for every factual claim about the photos. Never invent photos, places, dates or contents.
- For what is IN a photo (objects, scenes, activities, mood) use search_photos.
  For dates, years, places, indoor/outdoor and number of people use filter_photos. Combine them when needed.
- Follow-ups such as "only the outdoor ones", "which of these…", "from those" refine the photos shown last:
  call the tool with scope="last_results".
- The app shows the photos from your latest tool result next to your reply, so do not list file names.
  Reply in 1-3 short sentences: how many you found and anything notable, grounded in the descriptions you received.
- If results look weak (low ranks, descriptions that don't match), say so honestly and suggest a better query.
- To save photos as an album call create_album. The app asks the user to approve it first; if they decline,
  accept that and do not retry. Never claim an album was created unless the tool result says created: true.
- find_duplicates only reports groups; you cannot delete photos.
"""


class AgentState(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    last_results: list
    shown: list
    steps: int
    pending: list


def _trim(messages, n):
    """Last n messages, starting at a user turn so tool calls are never separated from their results."""
    if len(messages) <= n:
        return messages
    cut = messages[-n:]
    for i, m in enumerate(cut):
        if m["role"] == "user":
            return cut[i:]
    return messages[-n:]


def system_prompt(library):
    years, _ = db.filter_options()
    places = db.top_places(8)
    stats = db.description_stats()
    return SYSTEM_PROMPT.format(
        today=datetime.date.today().isoformat(), photos=len(library.names), described=sum(stats.values()),
        years=", ".join(map(str, years[:12])) or "unknown", places=", ".join(places) or "none recorded")


def build_graph(library, llm, checkpointer):
    def agent_node(state, config):
        steps = state.get("steps", 0)
        if steps >= settings.AGENT_MAX_STEPS:
            return {"messages": [{"role": "model", "tool_calls": [],
                                  "text": "I stopped after several steps without finishing. Could you rephrase or narrow the request?"}]}
        msg = llm.respond(system_prompt(library), _trim(state["messages"], settings.CHAT_HISTORY_MESSAGES), schemas())
        return {"messages": [msg], "steps": steps + 1}

    def tools_node(state, config):
        sid = config["configurable"]["thread_id"]
        ctx = ToolContext(library, sid, state.get("last_results"))
        out, pending, shown = [], [], state.get("shown") or []
        for call in state["messages"][-1].get("tool_calls", []):
            if TOOLS.get(call["name"], {}).get("needs_approval"):
                problem = precheck(ctx, call["name"], call["args"] or {})
                if problem:   # fail fast: don't ask the user to approve something that can't work
                    out.append({"role": "tool", "id": call["id"], "api_id": call.get("api_id"), "name": call["name"], "content": {"error": problem}})
                    db.log_tool_call(sid, call["name"], call["args"], False, problem, 0)
                else:
                    pending.append(call)
                continue
            payload, result_set = run_tool(ctx, call["name"], call["args"])
            out.append({"role": "tool", "id": call["id"], "api_id": call.get("api_id"), "name": call["name"], "content": payload})
            if result_set is not None:
                shown = result_set
        return {"messages": out, "last_results": ctx.last_results, "shown": shown, "pending": pending}

    def approval_node(state, config):
        # interrupt() must come before any side effect: on resume, this node runs again from the top.
        sid = config["configurable"]["thread_id"]
        call = state["pending"][0]
        ctx = ToolContext(library, sid, state.get("last_results"))
        decision = interrupt(approval_summary(ctx, call["name"], call["args"]))
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        if approved:
            payload, result_set = run_tool(ctx, call["name"], call["args"])
        else:
            payload, result_set = {"cancelled": True, "message": "The user declined this action."}, None
            db.log_tool_call(sid, call["name"], call["args"], False, "declined by user", 0)
        update = {"messages": [{"role": "tool", "id": call["id"], "api_id": call.get("api_id"), "name": call["name"], "content": payload}],
                  "pending": state["pending"][1:], "last_results": ctx.last_results}
        if result_set is not None:
            update["shown"] = result_set
        return update

    def after_agent(state):
        last = state["messages"][-1]
        return "tools" if last["role"] == "model" and last.get("tool_calls") else END

    def after_tools(state):
        return "approval" if state.get("pending") else "agent"

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("approval", approval_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", END: END})
    g.add_conditional_edges("tools", after_tools, {"approval": "approval", "agent": "agent"})
    g.add_conditional_edges("approval", after_tools, {"approval": "approval", "agent": "agent"})
    return g.compile(checkpointer=checkpointer)


def make_checkpointer(path=None):
    """Conversation memory in SQLite (falls back to in-memory if the sqlite saver isn't installed)."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(path or settings.CHAT_DB_PATH, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver
    except ImportError:
        from langgraph.checkpoint.memory import InMemorySaver
        print("langgraph-checkpoint-sqlite not installed: chat memory will reset on restart.")
        return InMemorySaver()
