"""Write AI descriptions for your photos and build the text index.

    python enrich.py                    # describe every photo that has no description yet
    python enrich.py --limit 50         # try it on a subset first
    python enrich.py --describer clip   # offline only, nothing leaves your machine
    python enrich.py --describer gemini --upgrade   # replace offline descriptions with Gemini ones
    python enrich.py --show 5           # print a few stored descriptions
"""
import argparse
import json

import db
import describer
from library import Library


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="describe at most this many photos")
    ap.add_argument("--describer", choices=["auto", "gemini", "clip"], default=None)
    ap.add_argument("--upgrade", action="store_true", help="re-describe photos that only have an offline description")
    ap.add_argument("--show", type=int, default=0, help="print N stored descriptions and exit")
    args = ap.parse_args()

    db.init_db()
    if args.show:
        rows = [r for r in db.photo_rows().values() if r.get("description")][:args.show]
        for r in rows:
            print(json.dumps({k: r[k] for k in ("filename", "description", "objects", "activities", "scene",
                                                "setting", "people_count", "mood", "source")}, indent=2))
        print(db.description_stats())
        return

    lib = Library()
    if not lib.names:
        print("No photos indexed yet. Add images to data/raw and run `python ingest.py` first.")
        return
    d = describer.make_describer(args.describer)
    print(f"Describing with: {d.source}")
    lib.enrich(limit=args.limit, describer=d, upgrade=args.upgrade)
    print("Descriptions by source:", db.description_stats())


if __name__ == "__main__":
    main()
