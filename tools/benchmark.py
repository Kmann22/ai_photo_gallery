"""Latency test:  python -m tools.benchmark   (run from the project root)"""
import os as _os, sys as _sys  # allow "python tools/x.py" as well as "python -m tools.x"
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import time
from library import Library

if __name__ == "__main__":
    lib = Library()
    prompts = ["beach", "mountains", "city night", "forest", "vehicles", "people"]
    lib.search_text("warm-up")
    times = []
    for p in prompts:
        t = time.perf_counter(); r = lib.search_text(p); dt = time.perf_counter() - t
        times.append(dt); print(f"{p!r}: {len(r)} results in {dt:.4f}s")
    print(f"Average: {sum(times) / len(times):.4f}s")
