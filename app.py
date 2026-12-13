"""Visual Diary: Flask app.  Run:  python app.py"""
import os
import re

from flask import Flask, render_template, request, send_from_directory, abort, jsonify, url_for

import config, db
from library import Library
from agent import AgentService
import watcher
import voice

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024

db.init_db()
library = Library()
assistant = AgentService(library)

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
VOICE_ENGINE = voice.engine()
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


@app.context_processor
def inject_globals():
    return {"voice_engine": VOICE_ENGINE}


# ---------- photo payloads ----------
def _exists(f):
    return os.path.exists(os.path.join(config.PROCESSED_DIR, f))


def _when(r):
    return f"{MONTHS[r['month'] - 1]} {r['year']}" if r and r.get("year") and r.get("month") else None


def _title(r, fn):
    if r and r.get("scene"):
        return r["scene"][:1].upper() + r["scene"][1:]
    if r and r.get("place"):
        return r["place"]
    return "A memory"


def _photo(fn, r):
    when, place = _when(r), (r or {}).get("place")
    title = _title(r, fn)
    second = place if place and place != title else when
    facts = [when]
    if r and r.get("people_count") is not None:
        facts.append("no people" if r["people_count"] == 0 else f"{r['people_count']} {'person' if r['people_count'] == 1 else 'people'}")
    if r and r.get("setting") in ("indoor", "outdoor"):
        facts.append(r["setting"])
    return {"id": fn, "url": f"/processed/{fn}", "href": url_for("photo_page", filename=fn),
            "title": title, "big": f"{title}\n— {second}" if second else title,
            "line": " · ".join(f for f in facts if f) or "Not described yet",
            "caption": " · ".join(b for b in (when, place) if b)}


def _photos(filenames, limit=None):
    names = [f for f in filenames if _exists(f)]
    if limit:
        names = names[:limit]
    rows = db.photo_rows(names) if names else {}
    return [_photo(f, rows.get(f)) for f in names]


def _search_mode():
    return "hybrid" if len(library.text) else "clip"


def _album_card(name, href, files, meta, badge):
    files = [f for f in files if _exists(f)]
    if not files:
        return None
    cover = files[0]
    backs = (files[1:3] + [cover, cover])[:2]
    return {"name": name, "href": href, "count": len(files), "meta": meta, "badge": badge,
            "cover": f"/processed/{cover}", "back1": f"/processed/{backs[0]}", "back2": f"/processed/{backs[1]}"}


# ---------- pages ----------
@app.route("/")
def home():
    return render_template("home.html", photos=_photos(db.recent_photos(24)), error=request.args.get("error"))


@app.route("/search", methods=["POST"])
def search_route():
    query = (request.form.get("query") or "").strip()
    if not query:
        return render_template("home.html", photos=_photos(db.recent_photos(24)), error="Type something to search for.")
    if not library.names:
        return render_template("home.html", photos=[], error="No photos indexed yet. Add images to data/raw and restart.")
    mode = _search_mode()
    names = [n for n, _, _ in library.search_hybrid(query)] if mode == "hybrid" else [n for n, _ in library.search_text(query)]
    return render_template("collection.html", eyebrow="Search results", title=query, mode=mode, photos=_photos(names))


@app.route("/search_image", methods=["POST"])
def search_image_route():
    f = request.files.get("image")
    if not f or not f.filename:
        return render_template("home.html", photos=_photos(db.recent_photos(24)), error="Choose an image to search with.")
    try:
        results = library.search_image(f.stream)
    except Exception:
        return render_template("home.html", photos=_photos(db.recent_photos(24)), error="That file couldn't be read as an image.")
    return render_template("collection.html", eyebrow="Visual look-alikes", title="Photos like yours", mode="image",
                           photos=_photos(n for n, _ in results))


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(os.path.join(app.root_path, "static"), "favicon.ico", max_age=86400)


@app.route("/processed/<path:filename>")
def serve_processed(filename):
    return send_from_directory(config.PROCESSED_DIR, filename, max_age=3600)


@app.route("/assistant")
def assistant_page():
    return render_template("ask.html", llm=assistant.enabled, described=sum(db.description_stats().values()),
                           total=len(library.names))


@app.route("/albums")
def view_albums():
    mine = [c for c in (_album_card(a["name"], url_for("view_user_album", album_id=a["id"]),
                                    db.user_album(a["id"])["photos"], f"{a['count']} photos", "Yours")
                        for a in db.list_user_albums()) if c]
    smart = [c for c in (_album_card(t, url_for("view_single_album", album_name=t), imgs,
                                     f"{len(imgs)} photos · grouped by AI", "Smart")
                         for t, imgs in library.albums.items()) if c]
    return render_template("albums.html", mine=mine, smart=smart)


def _album_page(name, files, badge, user_album_id=None):
    photos = _photos(files)
    rows = db.photo_rows([p["id"] for p in photos]) if photos else {}
    years = sorted({r["year"] for r in rows.values() if r.get("year")})
    span = (str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}") if years else None
    return render_template("album.html", name=name, photos=photos, badge=badge, span=span, user_album_id=user_album_id)


@app.route("/album/<album_name>")
def view_single_album(album_name):
    if album_name not in library.albums:
        abort(404)
    return _album_page(album_name, library.albums[album_name], "Smart album")


@app.route("/my-album/<int:album_id>")
def view_user_album(album_id):
    album = db.user_album(album_id)
    if not album:
        abort(404)
    return _album_page(album["name"], album["photos"], "Your album", album_id)


@app.route("/filter")
def filter_photos():
    return render_template("explore.html", described=sum(db.description_stats().values()))


@app.route("/photo/<path:filename>")
def photo_page(filename):
    rows = db.photo_rows([filename])
    if filename not in rows or not _exists(filename):
        abort(404)
    r = rows[filename]
    photo = _photo(filename, r)
    order = [f for f in db.recent_photos(100000) if _exists(f)]
    i = order.index(filename) if filename in order else 0
    prev_id = order[i - 1] if i > 0 else None
    next_id = order[i + 1] if i + 1 < len(order) else None
    similar = _photos([n for n, _ in library.find_similar(filename, top_k=6)])
    when = f"{r['day']} {MONTHS[r['month'] - 1]} {r['year']}" if r.get("year") and r.get("month") and r.get("day") else None
    return render_template("photo.html", photo=photo, r=r, when=when, similar=similar,
                           prev=url_for("photo_page", filename=prev_id) if prev_id else None,
                           next=url_for("photo_page", filename=next_id) if next_id else None,
                           position=f"{i + 1} / {len(order)}", albums=db.list_user_albums())


@app.route("/dashboard")
def dashboard():
    total, years, locs, _ = db.dashboard_stats()
    return render_template("logbook.html", total_photos=total, unique_years=years, locations_count=locs,
                           desc_stats=db.description_stats(), tool_stats=db.tool_call_stats(),
                           enrich=library.enrich_status, text_docs=len(library.text), llm=assistant.enabled,
                           model=config.GEMINI_MODEL, recent=_photos(db.recent_photos(6)), voice=VOICE_ENGINE,
                           waiting=max(0, len(library.names) - sum(db.description_stats().values())))


# ---------- JSON API ----------
@app.route("/api/collection")
def api_collection():
    kind, value = request.args.get("kind", "recent"), request.args.get("value", "")
    if kind == "place":
        names, title = db.photos_in_place(value), value
    elif kind == "album":
        if value not in library.albums:
            abort(404)
        names, title = library.albums[value], value
    else:
        names, title = db.recent_photos(30), "Recent"
    return jsonify(title=title, photos=_photos(names))


@app.route("/api/explore")
def api_explore():
    """Filters for the Explore page. Timeline counts ignore the year filter so every year stays clickable."""
    a = request.args
    year = int(a["year"]) if a.get("year", "").isdigit() else None
    setting = a.get("setting") if a.get("setting") in ("indoor", "outdoor") else None
    people = a.get("people")
    pmin, pmax = (1, 1) if people == "solo" else (2, None) if people == "group" else (None, None)
    place = (a.get("place") or "").strip() or None
    base = db.filter_photos(setting=setting, min_people=pmin, max_people=pmax)
    base = [f for f in base if library.has(f)]
    if place:
        in_place = set(db.photos_in_place(place))
        base = [f for f in base if f in in_place]
    in_year = set(db.filter_photos(year=year)) if year else None
    results = [f for f in base if in_year is None or f in in_year]
    by_recent = {f: i for i, f in enumerate(db.recent_photos(100000))}
    results.sort(key=lambda f: by_recent.get(f, 1e9))
    years = db.year_counts(base)
    limit = None if a.get("limit") == "all" else 12
    return jsonify(count=len(results), photos=_photos(results, limit=limit),
                   years=[{"year": y, "count": c} for y, c in years.items()],
                   places=db.place_counts([f for f in db.filter_photos(setting=setting, min_people=pmin, max_people=pmax)
                                            if library.has(f)])[:10])


@app.route("/api/photo/<path:filename>")
def api_photo(filename):
    rows = db.photo_rows([filename])
    if filename not in rows:
        abort(404)
    r = rows[filename]
    return jsonify({k: r.get(k) for k in ("filename", "date", "geolocation", "place", "description", "objects",
                                          "activities", "scene", "setting", "people_count", "mood", "source")})


@app.route("/api/albums/<int:album_id>/add", methods=["POST"])
def api_add_to_album(album_id):
    album = db.user_album(album_id)
    photo = ((request.get_json(silent=True) or {}).get("photo") or "").strip()
    if not album or not library.has(photo):
        return jsonify(error="Unknown album or photo."), 404
    if photo in album["photos"]:
        return jsonify(added=False, name=album["name"], message=f"Already in “{album['name']}”")
    db.add_to_user_album(album_id, [photo])
    return jsonify(added=True, name=album["name"], message=f"Added to “{album['name']}”")


def _session():
    sid = (request.get_json(silent=True) or {}).get("session_id") or request.args.get("session_id", "")
    if not SESSION_RE.match(sid or ""):
        abort(400, "bad session id")
    return sid


def _chat_response(result):
    result = dict(result)
    result["photos"] = _photos(result.get("photos") or [])
    if result.get("approval"):
        appr = dict(result["approval"])
        appr["photos"] = _photos(appr.get("photos") or [])
        result["approval"] = appr
    return jsonify(result)


def _llm_error(e):
    msg = str(e)
    if "API key" in msg or "PERMISSION_DENIED" in msg or "401" in msg or "403" in msg:
        hint = "Gemini rejected the API key. Check GEMINI_API_KEY in your .env."
    elif "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        hint = "Gemini rate limit reached. Wait a minute and try again."
    elif "400" in msg or "INVALID_ARGUMENT" in msg:
        hint = "Gemini rejected the request. Start a new chat; if it happens again, the details below help debug it."
    elif "404" in msg or "NOT_FOUND" in msg:
        hint = f"Model {config.GEMINI_MODEL!r} wasn't found. Set GEMINI_MODEL in .env to a current model id."
    else:
        hint = "The assistant hit an error talking to Gemini."
    app.logger.exception("assistant error")
    return jsonify(error=hint, detail=msg[:300]), 502


@app.route("/api/chat", methods=["POST"])
def api_chat():
    sid = _session()
    text = ((request.get_json(silent=True) or {}).get("message") or "").strip()[:2000]
    if not text:
        return jsonify(error="Type a message first."), 400
    if not library.names:
        return jsonify(error="No photos indexed yet. Add images to data/raw and restart."), 400
    try:
        return _chat_response(assistant.chat(sid, text))
    except Exception as e:
        return _llm_error(e)


@app.route("/api/chat/approve", methods=["POST"])
def api_chat_approve():
    sid = _session()
    approved = bool((request.get_json(silent=True) or {}).get("approved"))
    try:
        return _chat_response(assistant.resume(sid, approved))
    except Exception as e:
        return _llm_error(e)


@app.route("/api/chat/history")
def api_chat_history():
    return _chat_response(assistant.history(_session()))


@app.route("/api/status")
def api_status():
    return jsonify(llm=assistant.enabled, model=config.GEMINI_MODEL if assistant.enabled else None, voice=VOICE_ENGINE,
                   describer=config.DESCRIBER, photos=len(library.names), descriptions=db.description_stats(),
                   text_index=len(library.text), search_mode=_search_mode(), enrichment=library.enrich_status)


@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    """Spoken question -> text, with local Whisper. The browser engine never calls this."""
    if VOICE_ENGINE != "whisper":
        return jsonify(error="Local Whisper isn't enabled. Install faster-whisper or use the browser engine."), 400
    f = request.files.get("audio")
    if not f:
        return jsonify(error="No audio received."), 400
    data = f.read()
    if not data:
        return jsonify(error="The recording was empty."), 400
    if len(data) > config.MAX_AUDIO_MB * 1024 * 1024:
        return jsonify(error=f"Recording too long (max {config.MAX_AUDIO_MB} MB)."), 413
    suffix = ".ogg" if "ogg" in (f.mimetype or "") else ".mp4" if "mp4" in (f.mimetype or "") else ".webm"
    try:
        result = voice.transcribe(data, suffix)
    except Exception as e:
        app.logger.exception("transcription failed")
        return jsonify(error="Couldn't transcribe that recording.", detail=str(e)[:200]), 500
    if not result["text"]:
        return jsonify(error="I didn't catch any words. Try again a little closer to the mic."), 422
    return jsonify(result)


@app.route("/api/enrich", methods=["POST"])
def api_enrich():
    if library.enrich_status["running"]:
        return jsonify(started=False, status=library.enrich_status)
    library.enrich_in_background()
    return jsonify(started=True)


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return jsonify(error="Not found"), 404
    return render_template("home.html", photos=_photos(db.recent_photos(24)), error="That page doesn't exist."), 404


@app.errorhandler(413)
def too_big(_):
    if request.path.startswith("/api/"):
        return jsonify(error="File too large."), 413
    return render_template("home.html", photos=_photos(db.recent_photos(24)), error=f"Image too large (max {config.MAX_UPLOAD_MB} MB)."), 413


if __name__ == "__main__":
    library.ingest_all()                      # index anything already in data/raw (+ describe in background)
    if config.WATCH_FOLDER:
        watcher.start(library)                # and anything dropped in later
    print(f"Assistant: {'Gemini ' + config.GEMINI_MODEL if assistant.enabled else 'off (no GEMINI_API_KEY)'} · voice: {VOICE_ENGINE}")
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", use_reloader=False, threaded=True)
