"""Latency benchmark: where the time goes in one search, and how FAISS scales.

    python -m tools.latency                  # stage timings on your library
    python -m tools.latency --http           # also time the full /search request
    python -m tools.latency --scale          # FAISS lookup at 1k ... 100k vectors

Reports p50 (typical) and p95 (slow case) in milliseconds, plus the hardware, so the numbers
can be quoted honestly: "FAISS lookup X ms, end-to-end search Y ms (p95) on <CPU>, N photos".
"""
import os as _os, sys as _sys  # allow "python tools/x.py" as well as "python -m tools.x"
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import os
import platform
import time

import numpy as np
from tabulate import tabulate

import config

DEFAULT_QUERIES = ["beach at sunset", "a dog playing outside", "snowy mountains", "friends at dinner",
                   "city at night", "a group of people", "food on a table", "a person with a bicycle",
                   "graduation day", "forest path", "boats in a harbour", "birthday cake"]


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def timed(fn, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def hardware():
    info = {"cpu": platform.processor() or platform.machine(), "python": platform.python_version()}
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return info


def stage_timings(queries, reps, http):
    import clip_engine, text_index
    from library import Library
    import db
    db.init_db()
    lib = Library()
    if not lib.names:
        raise SystemExit("No photos indexed. Run python ingest.py first.")
    lib.search_hybrid("warm up", 10)                          # load models before timing
    stages = {
        "1 CLIP text encoding": lambda q: clip_engine.encode_text([q]),
        "2 FAISS lookup (top 30)": None,                      # needs the vector: filled per query below
        "3 text index search": (lambda q: lib.search_descriptions(q, 30)) if len(lib.text) else None,
        "4 hybrid search (all of the above + RRF)": lambda q: lib.search_hybrid(q, 30),
        "0 CLIP-only search (encode + FAISS)": lambda q: lib.search_text(q, 30),
    }
    results = {k: [] for k, f in stages.items() if f is not None or k.startswith("2")}
    for q in queries:
        vec = clip_engine.encode_text([q])[0]
        results["2 FAISS lookup (top 30)"] += timed(lambda: lib._search(vec, 30), reps)
        for name, fn in stages.items():
            if fn is not None:
                results[name] += timed(lambda: fn(q), reps)
    if http:
        import app as webapp
        client = webapp.app.test_client()
        results["5 full /search request (Flask + page)"] = []
        for q in queries:
            results["5 full /search request (Flask + page)"] += timed(lambda: client.post("/search", data={"query": q}), max(1, reps // 2))
    rows = [[k[2:], len(v), pct(v, 50), pct(v, 95), sum(v) / len(v)] for k, v in sorted(results.items())]
    return rows, {"photos": len(lib.names), "text_docs": len(lib.text)}


def scale_test(sizes, n_queries=200, dim=512):
    import faiss
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        x = rng.standard_normal((n, dim)).astype("float32")
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        t0 = time.perf_counter()
        index = faiss.IndexFlatIP(dim)
        index.add(x)
        build = (time.perf_counter() - t0) * 1000
        qs = rng.standard_normal((n_queries, dim)).astype("float32")
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        index.search(qs[:5], 30)
        times = []
        for q in qs:
            t = time.perf_counter()
            index.search(q.reshape(1, -1), 30)
            times.append((time.perf_counter() - t) * 1000)
        rows.append([f"{n:,}", build, pct(times, 50), pct(times, 95), x.nbytes / 1e6])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=5, help="repeats per query")
    ap.add_argument("--http", action="store_true", help="also time the full /search request")
    ap.add_argument("--scale", action="store_true", help="FAISS lookup on synthetic vectors at growing sizes")
    ap.add_argument("--sizes", default="1000,10000,50000,100000")
    ap.add_argument("--only-scale", action="store_true")
    args = ap.parse_args()

    report = {"hardware": hardware()}
    print("Hardware:", report["hardware"])
    qfile = os.path.join(config.BASE_DIR, "eval", "queries.json")
    queries = DEFAULT_QUERIES
    if os.path.exists(qfile):
        with open(qfile) as f:
            queries = [q["query"] for q in json.load(f)][:40] or DEFAULT_QUERIES
    if not args.only_scale:
        rows, lib_info = stage_timings(queries, args.reps, args.http)
        report.update(lib_info, stages=[dict(zip(["stage", "samples", "p50_ms", "p95_ms", "mean_ms"], r)) for r in rows])
        print(f"\nOne search, {lib_info['photos']} photos, {len(queries)} queries x {args.reps} repeats:")
        print(tabulate(rows, headers=["stage", "samples", "p50 ms", "p95 ms", "mean ms"], floatfmt=".2f"))
    if args.scale or args.only_scale:
        rows = scale_test([int(s) for s in args.sizes.split(",")])
        report["scale"] = [dict(zip(["vectors", "build_ms", "p50_ms", "p95_ms", "memory_mb"], r)) for r in rows]
        print("\nFAISS exact search (IndexFlatIP), synthetic 512-d vectors, top 30:")
        print(tabulate(rows, headers=["vectors", "build ms", "p50 ms", "p95 ms", "memory MB"], floatfmt=".2f"))
    out = os.path.join(config.BASE_DIR, "eval", "latency.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
