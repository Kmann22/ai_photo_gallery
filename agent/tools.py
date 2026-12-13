"""The agent's tools: plain Python functions over the Library and SQLite.

The LLM only chooses which tool to call and with what arguments; these functions do the work.
Tools that change data (create_album) are marked needs_approval, and the graph pauses for the user
before running them. Each tool returns (payload_for_llm, result_set):
result_set is the list of photo ids the user should see, and becomes the conversation's "last results"
so follow-ups such as "only the outdoor ones" can refine it.
"""
import time
from collections import Counter

import config
import db

MAX_PHOTOS_IN_CONTEXT = 12   # how many photo descriptions the LLM sees per tool call (grounding context)

SCOPE = {
    "type": "string", "enum": ["all", "last_results"],
    "description": "'all' searches the whole library; 'last_results' refines the photos shown in the previous step.",
}


def _summaries(ids, rows=None, extra=None):
    rows = rows if rows is not None else db.photo_rows(ids[:MAX_PHOTOS_IN_CONTEXT])
    out = []
    for i in ids[:MAX_PHOTOS_IN_CONTEXT]:
        r = rows.get(i, {})
        item = {"id": i, "date": r.get("date"), "place": r.get("place")}
        if r.get("description"):
            item["description"] = r["description"][:220]
            item["setting"] = r.get("setting")
            item["people"] = r.get("people_count")
        if extra and i in extra:
            item.update(extra[i])
        out.append(item)
    return out


class ToolContext:
    def __init__(self, library, session_id, last_results):
        self.library, self.session_id = library, session_id
        self.last_results = list(last_results or [])

    def scope_ids(self, scope):
        if scope == "last_results":
            if not self.last_results:
                raise ValueError("There are no previous results to refine. Search the whole library first.")
            return self.last_results
        return None


# ---------- tool functions ----------
def search_photos(ctx, query, scope="all", limit=24):
    within = ctx.scope_ids(scope)
    limit = max(1, min(int(limit), 60))
    hits = ctx.library.search_hybrid(query, top_k=limit, within=within)
    ids = [n for n, _, _ in hits]
    extra = {n: {"clip_rank": i["clip"], "text_rank": i["text"]} for n, _, i in hits}
    return {"query": query, "scope": scope, "count": len(ids),
            "note": "Ranked by hybrid relevance (CLIP + descriptions). Lower ranks are weaker matches.",
            "photos": _summaries(ids, extra=extra)}, ids


def filter_photos(ctx, year=None, place=None, setting=None, min_people=None, max_people=None,
                  date_from=None, date_to=None, scope="all"):
    within = ctx.scope_ids(scope)
    ids = db.filter_photos(year=year, place=place, setting=setting, min_people=min_people,
                           max_people=max_people, date_from=date_from, date_to=date_to, within=within)
    ids = [i for i in ids if ctx.library.has(i)]
    if within is not None:                      # keep the previous ranking order when refining
        order = {n: k for k, n in enumerate(within)}
        ids.sort(key=lambda n: order.get(n, 1e9))
    applied = {k: v for k, v in dict(year=year, place=place, setting=setting, min_people=min_people,
                                     max_people=max_people, date_from=date_from, date_to=date_to).items()
               if v not in (None, "")}
    note = None
    if setting or min_people is not None or max_people is not None:
        described = len(db.description_sources())
        note = f"Setting and people filters only work on described photos ({described} described)."
    return {"filters": applied, "scope": scope, "count": len(ids), "note": note,
            "photos": _summaries(ids)}, ids


def find_similar_photos(ctx, photo_id, limit=12, scope="all"):
    if not ctx.library.has(photo_id):
        raise ValueError(f"Unknown photo id {photo_id!r}")
    hits = ctx.library.find_similar(photo_id, top_k=max(1, min(int(limit), 60)), within=ctx.scope_ids(scope))
    ids = [n for n, _ in hits]
    sims = {n: {"similarity": round(s, 3)} for n, s in hits}
    return {"reference": photo_id, "count": len(ids), "photos": _summaries(ids, extra=sims)}, ids


def find_duplicates(ctx, scope="all", threshold=None):
    thr = float(threshold) if threshold else config.DUPLICATE_THRESHOLD
    thr = min(max(thr, 0.85), 0.999)
    groups = ctx.library.find_duplicates(within=ctx.scope_ids(scope), threshold=thr)
    ids = [p for g in groups for p in g["photos"]]
    return {"threshold": thr, "groups": len(groups), "photos_in_groups": len(ids),
            "duplicate_groups": groups[:20],
            "note": "Each group looks near-identical. Suggest keeping one per group; never delete anything."}, ids


def get_photo_details(ctx, photo_id):
    rows = db.photo_rows([photo_id])
    if photo_id not in rows:
        raise ValueError(f"Unknown photo id {photo_id!r}")
    r = rows[photo_id]
    return {k: r.get(k) for k in ("filename", "date", "geolocation", "place", "description", "objects",
                                  "activities", "scene", "setting", "people_count", "mood", "source")}, [photo_id]


def describe_collection(ctx, scope="last_results"):
    ids = ctx.scope_ids(scope) if scope == "last_results" else ctx.library.names
    rows = db.photo_rows(ids)
    years = Counter(r["year"] for r in rows.values() if r.get("year"))
    places = Counter(r["place"] for r in rows.values() if r.get("place"))
    settings = Counter(r["setting"] for r in rows.values() if r.get("setting"))
    objects = Counter(o.lower() for r in rows.values() for o in r.get("objects", []))
    scenes = Counter(r["scene"] for r in rows.values() if r.get("scene"))
    return {"photos": len(ids), "described": sum(1 for r in rows.values() if r.get("description")),
            "years": dict(years.most_common(10)), "places": dict(places.most_common(10)),
            "settings": dict(settings), "top_scenes": dict(scenes.most_common(8)),
            "top_objects": dict(objects.most_common(12)),
            "sample": _summaries(ids[:6], rows)}, None


def create_album(ctx, name, photo_ids=None, use_last_results=False):
    name = (name or "").strip()[:80]
    if not name:
        raise ValueError("An album needs a name.")
    ids = list(ctx.last_results) if use_last_results or not photo_ids else list(photo_ids)
    ids = [i for i in dict.fromkeys(ids) if ctx.library.has(i)]
    if not ids:
        raise ValueError("No valid photos to put in the album.")
    if db.user_album_exists(name):
        raise ValueError(f"An album called {name!r} already exists. Pick another name.")
    album_id = db.create_user_album(name, ids)
    return {"created": True, "album_id": album_id, "name": name, "photos": len(ids),
            "url": f"/my-album/{album_id}"}, ids


# ---------- registry ----------
TOOLS = {
    "search_photos": {
        "fn": search_photos, "needs_approval": False,
        "description": "Find photos matching a natural-language description (what is in them, the scene, activity, "
                       "mood). Uses hybrid retrieval: CLIP visual similarity plus the AI-written photo descriptions.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words."},
            "scope": SCOPE,
            "limit": {"type": "integer", "description": "Max photos to return (default 24)."}},
            "required": ["query"]},
    },
    "filter_photos": {
        "fn": filter_photos, "needs_approval": False,
        "description": "Exact metadata filters: year, place name (city/country/street, matched against the address), "
                       "indoor/outdoor setting, number of people, or a date range (YYYY-MM-DD). Use this rather than "
                       "search for dates, places and indoor/outdoor.",
        "parameters": {"type": "object", "properties": {
            "year": {"type": "integer"}, "place": {"type": "string"},
            "setting": {"type": "string", "enum": ["indoor", "outdoor"]},
            "min_people": {"type": "integer"}, "max_people": {"type": "integer"},
            "date_from": {"type": "string"}, "date_to": {"type": "string"}, "scope": SCOPE}},
    },
    "find_similar_photos": {
        "fn": find_similar_photos, "needs_approval": False,
        "description": "Photos that look visually similar to a given photo id.",
        "parameters": {"type": "object", "properties": {
            "photo_id": {"type": "string"}, "limit": {"type": "integer"}, "scope": SCOPE},
            "required": ["photo_id"]},
    },
    "find_duplicates": {
        "fn": find_duplicates, "needs_approval": False,
        "description": "Group near-duplicate photos (burst shots, re-saved copies). Read-only: it never deletes.",
        "parameters": {"type": "object", "properties": {
            "scope": SCOPE,
            "threshold": {"type": "number", "description": "CLIP similarity 0.85-0.999, default 0.95."}}},
    },
    "get_photo_details": {
        "fn": get_photo_details, "needs_approval": False,
        "description": "Date, full address and AI description of one photo.",
        "parameters": {"type": "object", "properties": {"photo_id": {"type": "string"}}, "required": ["photo_id"]},
    },
    "describe_collection": {
        "fn": describe_collection, "needs_approval": False,
        "description": "Statistics for the previous results or the whole library: years, places, indoor/outdoor, "
                       "common scenes and objects. Use it to summarise a set of photos.",
        "parameters": {"type": "object", "properties": {"scope": SCOPE}},
    },
    "create_album": {
        "fn": create_album, "needs_approval": True,
        "description": "Save photos as a new album. The user is asked to approve before it runs. Pass photo_ids, "
                       "or set use_last_results to save the photos currently shown.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
            "photo_ids": {"type": "array", "items": {"type": "string"}},
            "use_last_results": {"type": "boolean"}},
            "required": ["name"]},
    },
}


def schemas():
    return [{"name": n, "description": t["description"], "parameters": t["parameters"]} for n, t in TOOLS.items()]


def run_tool(ctx, name, args):
    """Execute one tool call. Never raises: errors go back to the LLM as data so it can recover."""
    t0 = time.perf_counter()
    tool = TOOLS.get(name)
    try:
        if tool is None:
            raise ValueError(f"Unknown tool {name!r}")
        payload, result_set = tool["fn"](ctx, **(args or {}))
        ok, err = True, None
    except TypeError as e:
        payload, result_set, ok, err = {"error": f"Bad arguments: {e}"}, None, False, str(e)
    except Exception as e:
        payload, result_set, ok, err = {"error": str(e)}, None, False, str(e)
    ms = (time.perf_counter() - t0) * 1000
    try:
        db.log_tool_call(ctx.session_id, name, args, ok, err, ms)
    except Exception:
        pass
    if result_set is not None:
        ctx.last_results = list(result_set)
    return payload, result_set


def precheck(ctx, name, args):
    """Validate a data-changing call before asking the user, so they never approve something that will fail."""
    if name == "create_album":
        name_ = (args.get("name") or "").strip()
        if not name_:
            return "An album needs a name."
        if db.user_album_exists(name_):
            return f"An album called {name_!r} already exists. Pick another name."
        ids = ctx.last_results if args.get("use_last_results") or not args.get("photo_ids") else args["photo_ids"]
        if not [i for i in ids if ctx.library.has(i)]:
            return "No valid photos to put in the album. Find some photos first."
    return None


def approval_summary(ctx, name, args):
    """What the user sees on the approval card."""
    if name == "create_album":
        ids = ctx.last_results if args.get("use_last_results") or not args.get("photo_ids") else args["photo_ids"]
        ids = [i for i in dict.fromkeys(ids) if ctx.library.has(i)]
        return {"action": name, "title": f"Create album “{args.get('name', '')}”",
                "detail": f"{len(ids)} photos will be saved to a new album.", "photos": ids[:8], "count": len(ids)}
    return {"action": name, "title": name, "detail": str(args), "photos": [], "count": 0}
