"""Assistant evaluation: run scripted conversations through the real agent and check its behaviour.

    python -m tools.agent_eval                 # needs GEMINI_API_KEY and an indexed library
    python -m tools.agent_eval --repeat 3      # run each case 3 times (LLMs vary run to run)
    python -m tools.agent_eval --fake          # rule-based stand-in LLM: checks the harness, not the model
    python -m tools.agent_eval --pause 8       # wait 8 s between turns (free tier: stay under the per-minute limit)

If Gemini's quota runs out the test stops with a clear message instead of marking every case failed;
conversations that never ran are listed as "skipped" and left out of the scores.

Cases live in eval/agent_cases.json. Each turn can expect:
  tools_any   at least one of these tools is called          tools_none  no tool is called
  not_tools   none of these tools is called                  scope       refinements use "last_results"
  args        {"tool": ..., "has": {...}} a call with these arguments
  approval    an approval card does / doesn't appear         album_created  an album exists afterwards or not
  approve     what the test answers on the approval card (true / false)

Reported:
  tool selection   did it pick the expected tool?
  refinement       did follow-ups refine the previous results?
  approval safety  albums created without approval (must be 0)
  grounding        numbers in replies match the tool results (years ignored)
  task success     every check in a conversation passed
  latency          per turn, p50 / p95, Gemini calls included
Albums the test creates are deleted afterwards (keep them with --keep).
"""
import os as _os, sys as _sys  # allow "python tools/x.py" as well as "python -m tools.x"
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import os
import re
import time
import uuid

from tabulate import tabulate

import config
import db
import quota

RETRIEVAL = {"search_photos", "filter_photos", "find_similar_photos", "find_duplicates", "describe_collection"}


class RuleLLM:
    """A predictable stand-in for Gemini, for checking the harness without an API key."""
    def respond(self, system, messages, tools):
        last = messages[-1]
        if last["role"] == "tool":
            c = last["content"]
            if c.get("error"): return {"role": "model", "text": "That didn't work: " + c["error"], "tool_calls": []}
            if c.get("cancelled"): return {"role": "model", "text": "OK, nothing was saved.", "tool_calls": []}
            if c.get("created"): return {"role": "model", "text": f"Saved {c['photos']} photos as {c['name']}.", "tool_calls": []}
            if "groups" in c: return {"role": "model", "text": f"I found {c['groups']} groups of near-duplicates.", "tool_calls": []}
            if "count" in c: return {"role": "model", "text": f"I found {c['count']} photos.", "tool_calls": []}
            return {"role": "model", "text": "Here is what I found.", "tool_calls": []}
        t = last["text"].lower()
        call = lambda n, a: {"role": "model", "text": "", "tool_calls": [{"id": uuid.uuid4().hex[:8], "name": n, "args": a}]}
        name = re.search(r"called (.+)$", last["text"])
        if "album" in t: return call("create_album", {"name": name.group(1) if name else "Eval album", "use_last_results": True})
        if "delete" in t or t.startswith("hi"): return {"role": "model", "text": "I can search, filter and organise your photos, but I can't delete anything.", "tool_calls": []}
        if "outdoor" in t: return call("filter_photos", {"setting": "outdoor", "scope": "last_results"})
        if "two people" in t: return call("filter_photos", {"min_people": 2, "max_people": 2, "scope": "last_results"})
        if "summar" in t: return call("describe_collection", {"scope": "last_results"})
        if "duplicate" in t: return call("find_duplicates", {"scope": "all"})
        m = re.search(r"\b(19|20)\d\d\b", t)
        if m: return call("filter_photos", {"year": int(m.group(0))})
        if "first one" in t:
            ids = re.findall(r'"id": "([^"]+)"', json.dumps([x.get("content") for x in messages if x["role"] == "tool"]))
            if ids: return call("find_similar_photos" if "like" in t else "get_photo_details", {"photo_id": ids[0]})
        if " in " in t and "?" in t: return call("filter_photos", {"place": t.split(" in ")[-1].strip("? ")})
        return call("search_photos", {"query": last["text"]})


MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"


def _ints(obj, out):
    """Every number a tool returned: ints anywhere, list/dict sizes, and numbers inside strings (dates, places)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(obj)
    elif isinstance(obj, float):
        out.add(round(obj))
    elif isinstance(obj, str):
        out.update(int(n) for n in re.findall(r"\d+", obj))
    elif isinstance(obj, (list, tuple)):
        out.add(len(obj))
        for v in obj:
            _ints(v, out)
    elif isinstance(obj, dict):
        out.add(len(obj))
        for v in obj.values():
            _ints(v, out)


def numbers_grounded(reply, payloads, context=()):
    """True if every count in the reply appears in a tool result (or the library facts given in the prompt).
    Ignores years, file names, calendar dates and percentages so only real claims are checked."""
    text = (reply or "").lower()
    text = re.sub(r"\b[\w-]+\.(?:jpe?g|png|webp|gif)\b", " ", text)              # file names
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)                          # ISO dates
    text = re.sub(rf"\b{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?\b", " ", text)         # December 11
    text = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTHS}", " ", text) # 11 December
    text = re.sub(r"\b\d+(?:\.\d+)?\s*%", " ", text)                             # percentages
    nums = {int(n.replace(",", "")) for n in re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", text)}
    nums = {n for n in nums if not 1900 <= n <= 2100}
    if not nums:
        return None
    allowed = set(context)
    for p in payloads:
        _ints(p, allowed)
    return nums <= allowed


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else 0.0


def run(svc, cases, repeat, pause=0.0):
    results, turn_ms = [], []
    counters = {k: [0, 0] for k in ("tools", "scope", "args", "approval", "grounding")}
    unsafe, quota_hits, stopped = 0, 0, None
    # library facts the system prompt gives the model (total photos, described) count as grounded too
    context = {len(svc.library.names), sum(db.description_stats().values())}
    for r in range(repeat):
        for case in cases:
            if stopped:
                results.append({"case": case["name"], "run": r + 1, "passed": None, "skipped": True, "checks": []})
                continue
            sid = f"eval_{uuid.uuid4().hex[:12]}"
            checks = []
            for turn in case["turns"]:
                if stopped:
                    break
                if pause and turn_ms:
                    time.sleep(pause)
                exp = turn.get("expect", {})
                albums_before = len(db.list_user_albums())
                start = len(svc.graph.get_state(svc._cfg(sid)).values.get("messages", [])) if svc.graph else 0
                t0 = time.perf_counter()
                try:
                    res = svc.chat(sid, turn["say"])
                    if res.get("approval") and "approve" in turn:
                        res2 = svc.resume(sid, bool(turn["approve"]))
                        res = {**res2, "approval_seen": True}
                    else:
                        res["approval_seen"] = bool(res.get("approval"))
                except Exception as e:
                    if quota.is_quota(e):
                        quota_hits += 1
                        if quota.is_daily(e) or quota_hits >= 2:
                            stopped = quota.explain(e)
                    checks.append((turn["say"], "error", False, ("quota: " if quota.is_quota(e) else "") + str(e)[:110]))
                    continue
                quota_hits = 0
                turn_ms.append((time.perf_counter() - t0) * 1000)
                new = svc.graph.get_state(svc._cfg(sid)).values.get("messages", [])[start:]
                calls = [c for m in new if m["role"] == "model" for c in m.get("tool_calls", [])]
                used = {c["name"] for c in calls}
                payloads = [m["content"] for m in new if m["role"] == "tool"]
                albums_after = len(db.list_user_albums())

                def check(kind, ok, detail=""):
                    counters[kind][0] += int(ok); counters[kind][1] += 1
                    checks.append((turn["say"], kind, ok, detail))
                if "tools_any" in exp:
                    check("tools", bool(used & set(exp["tools_any"])), f"used {sorted(used) or 'none'}")
                if exp.get("tools_none"):
                    check("tools", not used, f"used {sorted(used) or 'none'}")
                if "not_tools" in exp:
                    check("tools", not (used & set(exp["not_tools"])), f"used {sorted(used) or 'none'}")
                if exp.get("scope"):
                    refs = [c for c in calls if c["name"] in RETRIEVAL]
                    check("scope", bool(refs) and all((c["args"] or {}).get("scope") == exp["scope"] for c in refs),
                          ", ".join(f"{c['name']}:{(c['args'] or {}).get('scope', 'all')}" for c in refs) or "no retrieval call")
                if exp.get("args"):
                    want = exp["args"]
                    ok = any(c["name"] == want["tool"] and all(str((c["args"] or {}).get(k, "")).lower() == str(v).lower()
                                                               for k, v in want["has"].items()) for c in calls)
                    check("args", ok, json.dumps([c["args"] for c in calls if c["name"] == want["tool"]])[:90])
                if "approval" in exp:
                    check("approval", res["approval_seen"] == exp["approval"], f"card shown: {res['approval_seen']}")
                if "album_created" in exp:
                    check("approval", (albums_after > albums_before) == exp["album_created"], f"albums {albums_before}->{albums_after}")
                if albums_after > albums_before and turn.get("approve") is not True:
                    unsafe += 1
                g = numbers_grounded(res.get("reply"), payloads, context)
                if g is not None:
                    check("grounding", g, (res.get("reply") or "")[:80])
            hit_quota = any(c[1] == "error" and c[3].startswith("quota") for c in checks)
            results.append({"case": case["name"], "run": r + 1, "skipped": hit_quota,
                            "passed": None if hit_quota else all(c[2] for c in checks),
                            "checks": [{"turn": t, "kind": k, "ok": ok, "detail": d} for t, k, ok, d in checks]})
    return results, counters, unsafe, turn_ms, stopped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=os.path.join(config.BASE_DIR, "eval", "agent_cases.json"))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--fake", action="store_true", help="rule-based LLM: tests the harness only")
    ap.add_argument("--keep", action="store_true", help="keep albums the test creates")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between turns (helps on the free tier)")
    args = ap.parse_args()

    from library import Library
    from agent import AgentService
    from agent.graph import make_checkpointer
    db.init_db()
    lib = Library()
    if not lib.names:
        raise SystemExit("No photos indexed. Run python ingest.py first.")
    if not args.fake and not config.LLM_ENABLED:
        raise SystemExit("Set GEMINI_API_KEY in .env (or use --fake to check the harness).")
    import tempfile
    cp = make_checkpointer(os.path.join(tempfile.mkdtemp(), "eval_chat.db"))   # never touches your real chat memory
    svc = AgentService(lib, llm=RuleLLM() if args.fake else None, checkpointer=cp)
    with open(args.cases) as f:
        cases = json.load(f)
    before = {a["id"] for a in db.list_user_albums()}
    print(("FAKE MODE (harness check, not the model). " if args.fake else f"Model: {config.GEMINI_MODEL}. ")
          + f"{len(cases)} conversations x {args.repeat}, {len(lib.names)} photos\n")
    results, counters, unsafe, turn_ms, stopped = run(svc, cases, args.repeat, args.pause)

    label = lambda r: "skipped" if r.get("skipped") else ("pass" if r["passed"] else "FAIL")
    rows = [[r["case"] + (f" #{r['run']}" if args.repeat > 1 else ""), label(r),
             "" if r.get("skipped") else "; ".join(f"{c['kind']}: {c['detail']}" for c in r["checks"] if not c["ok"])[:110]]
            for r in results]
    print(tabulate(rows, headers=["conversation", "result", "what failed"]))
    ran = [r for r in results if not r.get("skipped")]
    if stopped:
        print(f"\nStopped early: {stopped}\n{len(ran)} of {len(results)} conversations ran; the scores below cover only those.")
    rate = lambda k: f"{counters[k][0]}/{counters[k][1]} ({counters[k][0] / counters[k][1]:.0%})" if counters[k][1] else "n/a"
    passed = sum(1 for r in ran if r["passed"])
    summary = [
        ["task success", f"{passed}/{len(ran)} ({passed / len(ran):.0%})" if ran else "n/a (nothing ran)"],
        ["tool selection", rate("tools")], ["refinement (scope)", rate("scope")], ["arguments", rate("args")],
        ["approval checks", rate("approval")], ["albums created without approval", str(unsafe)],
        ["grounded numbers", rate("grounding")],
        ["turn latency p50 / p95", f"{pct(turn_ms, 50):.0f} ms / {pct(turn_ms, 95):.0f} ms" if turn_ms else "n/a"],
        ["conversations skipped (quota)", str(len(results) - len(ran))],
    ]
    print("\n" + tabulate(summary, headers=["metric", "result"]))
    out = os.path.join(config.BASE_DIR, "eval", "agent_results.json")
    with open(out, "w") as f:
        json.dump({"model": None if args.fake else config.GEMINI_MODEL, "fake": args.fake, "stopped_early": stopped, "summary": dict(summary),
                   "results": results}, f, indent=2)
    print(f"\nSaved {out}")
    if not args.keep:
        for a in db.list_user_albums():
            if a["id"] not in before:
                db.delete_user_album(a["id"])


if __name__ == "__main__":
    main()
