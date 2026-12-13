"""Build a retrieval test set with known answers from COCO, so nothing needs hand-labelling.

COCO's human annotations say exactly which objects (and how many people) are in every image,
so for a query like "a dog and a frisbee" we already know which photos are correct.

One command (downloads COCO's labels once, ~250 MB, then only the images it picks):
    python -m tools.build_coco_eval --download --n 1000
    python ingest.py               (index + describe the images)
    python -m tools.evaluate       (scores CLIP vs descriptions vs hybrid, per query type)

Already downloaded COCO yourself? Point at it instead:
    python -m tools.build_coco_eval --annotations annotations/instances_val2017.json --images val2017 --n 1000 --copy

Query types written to eval/queries.json:
  object    "a giraffe"                     -> images containing that object
  pair      "a dog and a frisbee"           -> images containing both
  person    "a person with a surfboard"     -> people + that object
  counting  "two people", "a big group of people", "a photo with no people"
            -> from COCO's person counts (CLIP is weak at counting; descriptions record people_count)
"""
import os as _os, sys as _sys  # allow "python tools/x.py" as well as "python -m tools.x"
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import json
import os
import random
import shutil
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CACHE = os.path.join(BASE, "eval", "coco")


def fetch(url, dest, tries=4):
    """Download url to dest (atomic, with retries). Returns True on success."""
    tmp = dest + ".part"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return True
        except Exception as e:
            if attempt == tries - 1:
                print(f"  failed: {url} ({e})")
            time.sleep(2 * (attempt + 1))
    return False


def ensure_annotations(split):
    """Download and unpack COCO's label file once into eval/coco/."""
    path = os.path.join(CACHE, f"instances_{split}2017.json")
    if os.path.exists(path):
        return path
    os.makedirs(CACHE, exist_ok=True)
    zpath = os.path.join(CACHE, "annotations_trainval2017.zip")
    if not os.path.exists(zpath):
        print(f"Downloading COCO labels (~250 MB, once) from {ANN_URL} ...")
        if not fetch(ANN_URL, zpath):
            raise SystemExit("Couldn't download the labels. Download the zip yourself and use --annotations.")
    with zipfile.ZipFile(zpath) as z:
        with z.open(f"annotations/instances_{split}2017.json") as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return path


def download_images(images, dest, workers=8):
    """Fetch only the chosen images by their COCO links (no 800 MB / 18 GB zip)."""
    os.makedirs(dest, exist_ok=True)
    todo = [im for im in images if not os.path.exists(os.path.join(dest, im["file_name"]))]
    print(f"Downloading {len(todo)} images into {dest} ({len(images) - len(todo)} already there) ...")
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for ok in pool.map(lambda im: fetch(im["coco_url"], os.path.join(dest, im["file_name"])), todo):
            done += ok
            if done and done % 100 == 0:
                print(f"  {done}/{len(todo)}")
    print(f"Downloaded {done}/{len(todo)} images.")


def article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="fetch COCO labels and only the chosen images")
    ap.add_argument("--split", choices=["val", "train"], default="val", help="COCO split (val: 5k images, train: 118k)")
    ap.add_argument("--annotations", help="path to instances_val2017.json (skip with --download)")
    ap.add_argument("--images", help="folder with the COCO images (needed for --copy)")
    ap.add_argument("--n", type=int, default=500, help="how many images to use (default 500; 5000 = all of val2017)")
    ap.add_argument("--copy", action="store_true", help="copy the chosen images into data/raw")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-relevant", type=int, default=4, help="skip queries with fewer correct images")
    ap.add_argument("--out", default=os.path.join(BASE, "eval", "queries.json"))
    args = ap.parse_args()
    if not args.annotations:
        if not args.download:
            ap.error("give --annotations, or use --download")
        args.annotations = ensure_annotations(args.split)

    with open(args.annotations) as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    rng = random.Random(args.seed)
    chosen = sorted(images) if args.n >= len(images) else sorted(rng.sample(sorted(images), args.n))
    chosen_set = set(chosen)

    objects = defaultdict(set)          # file -> object names (ignoring tiny background objects)
    big_people = Counter()              # file -> people taking up at least 1% of the frame
    all_people = Counter()              # file -> people of any size
    for a in coco["annotations"]:
        if a["image_id"] not in chosen_set or a.get("iscrowd"):
            continue
        im = images[a["image_id"]]
        fn, frac = im["file_name"], a["area"] / float(im["width"] * im["height"])
        name = cats[a["category_id"]]
        if name == "person":
            all_people[fn] += 1
            if frac >= .01:
                big_people[fn] += 1
        if frac >= .005:
            objects[fn].add(name)
    files = [images[i]["file_name"] for i in chosen]
    for fn in files:
        objects.setdefault(fn, set())

    n = len(files)
    max_rel = max(args.min_relevant + 1, int(n * .12))      # very common objects make P@10 trivial
    freq = Counter(o for fn in files for o in objects[fn])
    queries = []

    # single objects, spread across rare to common
    usable = sorted([o for o, c in freq.items() if args.min_relevant <= c <= max_rel and o != "person"], key=lambda o: freq[o])
    step = max(1, len(usable) // 30)
    for o in usable[::step][:30]:
        rel = [fn for fn in files if o in objects[fn]]
        queries.append({"query": article(o), "type": "object", "relevant": rel})

    # object pairs that appear together
    pairs = Counter()
    for fn in files:
        objs = sorted(o for o in objects[fn] if o != "person")
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                pairs[(objs[i], objs[j])] += 1
    for (a, b), c in pairs.most_common():
        if len([q for q in queries if q["type"] == "pair"]) >= 15:
            break
        if c >= args.min_relevant and freq[a] <= max_rel * 2 and freq[b] <= max_rel * 2:
            rel = [fn for fn in files if a in objects[fn] and b in objects[fn]]
            queries.append({"query": f"{article(a)} and {article(b)}", "type": "pair", "relevant": rel})

    # a person with an object
    with_person = Counter(o for fn in files if big_people[fn] for o in objects[fn] if o != "person")
    for o, c in with_person.most_common():
        if len([q for q in queries if q["type"] == "person"]) >= 10:
            break
        if c >= args.min_relevant and freq[o] <= max_rel * 2:
            rel = [fn for fn in files if big_people[fn] and o in objects[fn]]
            queries.append({"query": f"a person with {article(o)}", "type": "person", "relevant": rel})

    # counting
    counting = [
        ("a photo of one person on their own", lambda fn: big_people[fn] == 1 and all_people[fn] == 1),
        ("two people together", lambda fn: big_people[fn] == 2 and all_people[fn] == 2),
        ("a group of four or more people", lambda fn: big_people[fn] >= 4),
        ("a big crowd of people", lambda fn: all_people[fn] >= 10),
        ("a photo with no people in it", lambda fn: all_people[fn] == 0),
    ]
    for text, test in counting:
        rel = [fn for fn in files if test(fn)]
        if len(rel) >= args.min_relevant:
            queries.append({"query": text, "type": "counting", "relevant": rel})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(queries, f, indent=1)
    with open(os.path.join(os.path.dirname(args.out), "coco_subset.txt"), "w") as f:
        f.write("\n".join(files))
    by_type = Counter(q["type"] for q in queries)
    print(f"{len(queries)} queries over {n} images -> {args.out}  ({dict(by_type)})")

    if args.download:
        import config
        download_images([images[i] for i in chosen], config.RAW_DIR)
        print("Next: python ingest.py, then python -m tools.evaluate")
    elif args.copy:
        if not args.images:
            ap.error("--copy needs --images")
        import config                      # respects PHOTO_DATA_DIR if you keep photos elsewhere
        raw = config.RAW_DIR
        copied = 0
        for fn in files:
            src, dst = os.path.join(args.images, fn), os.path.join(raw, fn)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
        print(f"Copied {copied} images into {raw}. Next: python ingest.py, then python -m tools.evaluate")


if __name__ == "__main__":
    main()
