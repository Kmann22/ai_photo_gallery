"""SQLite access: photo metadata, AI descriptions, user albums and tool-call logs."""
import json
import sqlite3
import time
from contextlib import closing
from collections import Counter

import config

NO_LOCATION = ("N/A", "Unknown location", "Geocoder timed out")


def connect():
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(connect()) as conn, conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS photos_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL UNIQUE,
                year INTEGER, month INTEGER, day INTEGER,
                geolocation TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_year ON photos_metadata(year);

            -- one structured description per photo, written by Gemini or the offline CLIP tagger
            CREATE TABLE IF NOT EXISTS photo_descriptions (
                filename TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                objects TEXT,            -- JSON list
                activities TEXT,         -- JSON list
                scene TEXT,
                setting TEXT,            -- 'indoor' | 'outdoor' | 'unknown'
                people_count INTEGER,
                mood TEXT,
                source TEXT NOT NULL,    -- 'gemini' | 'clip'
                created_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_setting ON photo_descriptions(setting);

            -- albums created by the user through the assistant (separate from the automatic clusters)
            CREATE TABLE IF NOT EXISTS user_albums (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at REAL
            );
            CREATE TABLE IF NOT EXISTS user_album_photos (
                album_id INTEGER NOT NULL REFERENCES user_albums(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                position INTEGER,
                PRIMARY KEY (album_id, filename)
            );

            -- every agent tool call, for the dashboard and the evaluation
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT, tool TEXT, args TEXT,
                ok INTEGER, error TEXT, ms REAL, created_at REAL
            );
        """)


# ---------- photo metadata ----------
def has_photo(filename):
    with closing(connect()) as conn:
        return conn.execute("SELECT 1 FROM photos_metadata WHERE filename=?", (filename,)).fetchone() is not None


def add_photo(filename, year, month, day, geolocation):
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO photos_metadata (filename, year, month, day, geolocation) VALUES (?,?,?,?,?)",
            (filename, year, month, day, geolocation))


def _address_parts(address):
    """Split an address and drop postcodes ('52100', 'SE1 7PB', 'EC4A 2DY')."""
    def postcode(p):
        compact = p.replace(" ", "")
        return any(c.isdigit() for c in compact) and len(compact) <= 8
    return [p.strip() for p in address.split(",") if p.strip() and not postcode(p.strip())]


def short_place(address):
    """'Via Roma, Arezzo, Toscana, 52100, Italia' -> 'Arezzo'. Returns None for missing locations."""
    if not address or address in NO_LOCATION:
        return None
    parts = _address_parts(address)
    if not parts:
        return None
    if len(parts) >= 3:
        return parts[-3]          # street…, CITY, region, country
    return parts[0]


def filter_options():
    with closing(connect()) as conn:
        years = [r[0] for r in conn.execute(
            "SELECT DISTINCT year FROM photos_metadata WHERE year IS NOT NULL ORDER BY year DESC")]
        marks = ",".join("?" * len(NO_LOCATION))
        locations = [r[0] for r in conn.execute(
            f"SELECT DISTINCT geolocation FROM photos_metadata WHERE geolocation IS NOT NULL "
            f"AND geolocation NOT IN ({marks}) ORDER BY geolocation", NO_LOCATION)]
    return years, locations


def top_places(limit=10):
    """Short place names, most photographed first."""
    counts = Counter()
    with closing(connect()) as conn:
        for loc, n in conn.execute("SELECT geolocation, COUNT(*) FROM photos_metadata GROUP BY geolocation"):
            p = short_place(loc)
            if p:
                counts[p] += n
    return [p for p, _ in counts.most_common(limit)]


def country_of(address):
    if not address or address in NO_LOCATION:
        return None
    parts = _address_parts(address)
    return parts[-1] if len(parts) >= 2 else None


def place_counts(filenames=None):
    """[{name, country, count}] by short place name, most photos first. Optionally within some photos."""
    keep = set(filenames) if filenames is not None else None
    counts, country = Counter(), {}
    with closing(connect()) as conn:
        for fn, loc in conn.execute("SELECT filename, geolocation FROM photos_metadata"):
            if keep is not None and fn not in keep:
                continue
            p = short_place(loc)
            if p:
                counts[p] += 1
                country.setdefault(p, country_of(loc))
    return [{"name": p, "country": country.get(p), "count": n} for p, n in counts.most_common()]


def year_counts(filenames=None):
    """{year: photos} for the timeline, optionally within some photos."""
    keep = set(filenames) if filenames is not None else None
    out = Counter()
    with closing(connect()) as conn:
        for fn, y in conn.execute("SELECT filename, year FROM photos_metadata WHERE year IS NOT NULL"):
            if keep is None or fn in keep:
                out[y] += 1
    return dict(sorted(out.items()))


def add_to_user_album(album_id, filenames):
    with closing(connect()) as conn, conn:
        start = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM user_album_photos WHERE album_id=?", (album_id,)).fetchone()[0]
        conn.executemany("INSERT OR IGNORE INTO user_album_photos (album_id, filename, position) VALUES (?,?,?)",
                         [(album_id, f, start + i) for i, f in enumerate(filenames)])


def photo_rows(filenames=None):
    """Metadata + description for each photo, as dicts keyed by filename."""
    sql = """SELECT m.filename, m.year, m.month, m.day, m.geolocation,
                    d.description, d.objects, d.activities, d.scene, d.setting, d.people_count, d.mood, d.source
             FROM photos_metadata m LEFT JOIN photo_descriptions d ON d.filename = m.filename"""
    with closing(connect()) as conn:
        rows = conn.execute(sql).fetchall()
    out = {}
    wanted = set(filenames) if filenames is not None else None
    for r in rows:
        if wanted is not None and r["filename"] not in wanted:
            continue
        d = dict(r)
        d["objects"] = json.loads(d["objects"]) if d["objects"] else []
        d["activities"] = json.loads(d["activities"]) if d["activities"] else []
        d["place"] = short_place(d["geolocation"])
        d["date"] = f"{d['year']:04d}-{d['month']:02d}-{d['day']:02d}" if d["year"] else None
        out[d["filename"]] = d
    return out


def filter_photos(year=None, location=None, place=None, setting=None, min_people=None, max_people=None,
                  date_from=None, date_to=None, within=None):
    """Exact metadata filters. `place` matches the short name or any part of the address."""
    sql = """SELECT m.filename, m.geolocation FROM photos_metadata m
             LEFT JOIN photo_descriptions d ON d.filename = m.filename WHERE 1=1"""
    params = []
    if year:
        sql += " AND m.year=?"
        params.append(int(year))
    if location:
        sql += " AND m.geolocation = ?"
        params.append(location)
    if place:
        sql += " AND LOWER(m.geolocation) LIKE ?"
        params.append(f"%{place.lower()}%")
    if setting:
        sql += " AND d.setting = ?"
        params.append(setting.lower())
    if min_people is not None:
        sql += " AND d.people_count >= ?"
        params.append(int(min_people))
    if max_people is not None:
        sql += " AND d.people_count <= ?"
        params.append(int(max_people))
    if date_from:
        sql += " AND printf('%04d-%02d-%02d', m.year, m.month, m.day) >= ?"
        params.append(date_from)
    if date_to:
        sql += " AND printf('%04d-%02d-%02d', m.year, m.month, m.day) <= ?"
        params.append(date_to)
    sql += " ORDER BY m.year, m.month, m.day, m.filename"
    with closing(connect()) as conn:
        names = [r[0] for r in conn.execute(sql, params)]
    if within is not None:
        keep = set(within)
        names = [n for n in names if n in keep]
    return names


def photos_in_place(place):
    """All photos whose short place name equals `place`."""
    with closing(connect()) as conn:
        rows = conn.execute("SELECT filename, geolocation FROM photos_metadata ORDER BY year, month, day").fetchall()
    return [r[0] for r in rows if short_place(r[1]) == place]


def recent_photos(limit=30):
    with closing(connect()) as conn:
        return [r[0] for r in conn.execute(
            "SELECT filename FROM photos_metadata ORDER BY year DESC, month DESC, day DESC, id DESC LIMIT ?",
            (limit,))]


def dashboard_stats():
    with closing(connect()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM photos_metadata").fetchone()[0]
        years = conn.execute("SELECT COUNT(DISTINCT year) FROM photos_metadata WHERE year IS NOT NULL").fetchone()[0]
        marks = ",".join("?" * len(NO_LOCATION))
        locs = conn.execute(
            f"SELECT COUNT(DISTINCT geolocation) FROM photos_metadata WHERE geolocation IS NOT NULL "
            f"AND geolocation NOT IN ({marks})", NO_LOCATION).fetchone()[0]
        recent = [tuple(r) for r in conn.execute(
            "SELECT filename, printf('%04d-%02d-%02d', year, month, day), geolocation "
            "FROM photos_metadata ORDER BY id DESC LIMIT 10")]
    return total, years, locs, recent


# ---------- descriptions ----------
def save_description(filename, desc, source):
    with closing(connect()) as conn, conn:
        conn.execute("""INSERT OR REPLACE INTO photo_descriptions
            (filename, description, objects, activities, scene, setting, people_count, mood, source, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)""", (
            filename, desc.get("description", ""), json.dumps(desc.get("objects", [])),
            json.dumps(desc.get("activities", [])), desc.get("scene"), (desc.get("setting") or "unknown").lower(),
            desc.get("people_count"), desc.get("mood"), source, time.time()))


def description_sources():
    """filename -> 'gemini' | 'clip' for every described photo."""
    with closing(connect()) as conn:
        return {r[0]: r[1] for r in conn.execute("SELECT filename, source FROM photo_descriptions")}


def description_stats():
    with closing(connect()) as conn:
        rows = conn.execute("SELECT source, COUNT(*) FROM photo_descriptions GROUP BY source").fetchall()
    return {r[0]: r[1] for r in rows}


# ---------- user albums ----------
def create_user_album(name, filenames):
    with closing(connect()) as conn, conn:
        cur = conn.execute("INSERT INTO user_albums (name, created_at) VALUES (?,?)", (name, time.time()))
        album_id = cur.lastrowid
        conn.executemany("INSERT OR IGNORE INTO user_album_photos (album_id, filename, position) VALUES (?,?,?)",
                         [(album_id, f, i) for i, f in enumerate(filenames)])
    return album_id


def user_album_exists(name):
    with closing(connect()) as conn:
        return conn.execute("SELECT 1 FROM user_albums WHERE LOWER(name)=LOWER(?)", (name,)).fetchone() is not None


def list_user_albums():
    """[{id, name, count, cover}] newest first."""
    with closing(connect()) as conn:
        albums = conn.execute("""SELECT a.id, a.name, COUNT(p.filename) AS count,
                                        (SELECT filename FROM user_album_photos WHERE album_id=a.id
                                         ORDER BY position LIMIT 1) AS cover
                                 FROM user_albums a LEFT JOIN user_album_photos p ON p.album_id = a.id
                                 GROUP BY a.id ORDER BY a.created_at DESC""").fetchall()
    return [dict(a) for a in albums]


def delete_user_album(album_id):
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM user_album_photos WHERE album_id=?", (album_id,))
        conn.execute("DELETE FROM user_albums WHERE id=?", (album_id,))


def user_album(album_id):
    with closing(connect()) as conn:
        a = conn.execute("SELECT id, name FROM user_albums WHERE id=?", (album_id,)).fetchone()
        if not a:
            return None
        files = [r[0] for r in conn.execute(
            "SELECT filename FROM user_album_photos WHERE album_id=? ORDER BY position", (album_id,))]
    return {"id": a["id"], "name": a["name"], "photos": files}


# ---------- tool-call log ----------
def log_tool_call(session_id, tool, args, ok, error, ms):
    with closing(connect()) as conn, conn:
        conn.execute("INSERT INTO tool_calls (session_id, tool, args, ok, error, ms, created_at) VALUES (?,?,?,?,?,?,?)",
                     (session_id, tool, json.dumps(args, default=str)[:2000], int(ok), error, ms, time.time()))


def tool_call_stats():
    with closing(connect()) as conn:
        rows = conn.execute("""SELECT tool, COUNT(*) AS calls, SUM(ok) AS ok, AVG(ms) AS ms
                               FROM tool_calls GROUP BY tool ORDER BY calls DESC""").fetchall()
    return [dict(r) for r in rows]
