"""Index photos without starting the web server:  python ingest.py
Also writes descriptions and the text index unless you pass --no-describe."""
import sys

import config
import db
from library import Library

if __name__ == "__main__":
    db.init_db()
    lib = Library()
    lib.ingest_all(enrich_background=False)
    if "--no-describe" not in sys.argv and config.AUTO_ENRICH:
        lib.enrich()
