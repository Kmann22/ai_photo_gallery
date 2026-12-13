"""Retrieval evaluation: does the AI layer actually beat plain CLIP?

    python -m tools.evaluate                       # run eval/queries.json, print a table, save eval/results.json
    python -m tools.evaluate --k 10
    python -m tools.evaluate --suggest "five friends at graduation"   # helper for labelling a new query

eval/queries.json is a list of {"query": "...", "relevant": ["IMG_001.jpg", ...]}.
Label 30-50 queries by hand (use --suggest to see candidates), mixing:
  - visual queries ("sunset over the sea"),
  - detail queries CLIP struggles with ("someone holding a certificate", "two people eating"),
  - place/setting queries ("outdoor photos in Arezzo").

Metrics per mode (clip | text | hybrid):
  Precision@K  share of the top K that are relevant
  Recall@K     share of all relevant photos found in the top K
  nDCG@K       rewards relevant photos ranked higher
  MRR          1 / rank of the first relevant photo
  latency      average milliseconds per query
"""
import os as _os, sys as _sys  # allow "python tools/x.py" as well as "python -m tools.x"
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import math
import os
import time

from tabulate import tabulate

import config
import db
from library import Library

EVAL_DIR = os.path.join(config.BASE_DIR, "eval")


def precision_at_k(ranked, relevant, k):
    return sum(1 for r in ranked[:k] if r in relevant) / k


def recall_at_k(ranked, relevant, k):
    return sum(1 for r in ranked[:k] if r in relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def mrr(ranked, relevant):
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1 / i
    return 0.0


def run_mode(lib, mode, query, depth):
    if mode == "clip":
        return [n for n, _ in lib.search_text(query, depth)]
    if mode == "text":
        return [n for n, _ in lib.search_descriptions(query, depth)]
    return [n for n, _, _ in lib.search_hybrid(query, depth)]


def pct(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else 0.0


def evaluate(lib, queries, k, modes):
    rows, per_query = [], []
    run_mode(lib, "hybrid" if "hybrid" in modes else "clip", "warm up", 10)   # load models before timing
    for mode in modes:
        totals = {"p": 0, "r": 0, "ndcg": 0, "mrr": 0, "ms": 0}
        times = []
        for q in queries:
            relevant = set(q["relevant"])
            t0 = time.perf_counter()
            ranked = run_mode(lib, mode, q["query"], max(k, 50))
            ms = (time.perf_counter() - t0) * 1000
            times.append(ms)
            scores = {"p": precision_at_k(ranked, relevant, k), "r": recall_at_k(ranked, relevant, k),
                      "ndcg": ndcg_at_k(ranked, relevant, k), "mrr": mrr(ranked, relevant), "ms": ms}
            for key in totals:
                totals[key] += scores[key]
            per_query.append({"mode": mode, "query": q["query"], "type": q.get("type", "custom"),
                              **{key: round(v, 4) for key, v in scores.items()}})
        n = len(queries)
        rows.append([mode, totals["p"] / n, totals["r"] / n, totals["ndcg"] / n, totals["mrr"] / n,
                     pct(times, 50), pct(times, 95)])
    return rows, per_query


def by_type(per_query, modes, k):
    """nDCG@K and P@K per query type and mode: shows WHERE hybrid helps (e.g. counting)."""
    types = sorted({r["type"] for r in per_query})
    table = []
    for t in types:
        row = [t, sum(1 for r in per_query if r["type"] == t and r["mode"] == modes[0])]
        for m in modes:
            rs = [r for r in per_query if r["type"] == t and r["mode"] == m]
            row += [sum(r["ndcg"] for r in rs) / len(rs), sum(r["p"] for r in rs) / len(rs)]
        table.append(row)
    headers = ["type", "queries"] + [h for m in modes for h in (f"{m} nDCG@{k}", f"{m} P@{k}")]
    return table, headers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default=os.path.join(EVAL_DIR, "queries.json"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--suggest", metavar="QUERY", help="print hybrid candidates with descriptions, to help labelling")
    args = ap.parse_args()

    db.init_db()
    lib = Library()
    if not lib.names:
        print("No photos indexed. Run python ingest.py first.")
        return

    if args.suggest:
        rows = db.photo_rows()
        for n, s, info in lib.search_hybrid(args.suggest, 25):
            d = (rows.get(n, {}).get("description") or "")[:90]
            print(f"{n:<28} clip#{info['clip'] or '-':<4} text#{info['text'] or '-':<4} {d}")
        return

    if not os.path.exists(args.queries):
        print(f"No {args.queries}. Copy eval/queries.example.json to eval/queries.json and label your own photos.")
        return
    with open(args.queries) as f:
        queries = [q for q in json.load(f) if q.get("relevant")]
    known = set(lib.names)
    for q in queries:
        missing = [r for r in q["relevant"] if r not in known]
        if missing:
            print(f"warning: {q['query']!r} lists photos that aren't indexed: {missing[:3]}")
    if not queries:
        print("No labelled queries (each needs a non-empty 'relevant' list).")
        return

    modes = ["clip"] + (["text", "hybrid"] if len(lib.text) else [])
    if len(modes) == 1:
        print("Text index is empty, so only CLIP is evaluated. Run python enrich.py first.")
    rows, per_query = evaluate(lib, queries, args.k, modes)
    k = args.k
    print(f"\n{len(queries)} queries, {len(lib.names)} photos, descriptions: {db.description_stats()}\n")
    print(tabulate(rows, headers=["mode", f"P@{k}", f"R@{k}", f"nDCG@{k}", "MRR", "p50 ms", "p95 ms"], floatfmt=".3f"))
    type_rows, type_headers = by_type(per_query, modes, k)
    print("\nBy query type:")
    print(tabulate(type_rows, headers=type_headers, floatfmt=".3f"))
    out = os.path.join(EVAL_DIR, "results.json")
    with open(out, "w") as f:
        json.dump({"k": k, "queries": len(queries), "descriptions": db.description_stats(),
                   "summary": [dict(zip(["mode", "precision", "recall", "ndcg", "mrr", "p50_ms", "p95_ms"], r)) for r in rows],
                   "by_type": [dict(zip(type_headers, r)) for r in type_rows],
                   "per_query": per_query}, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
