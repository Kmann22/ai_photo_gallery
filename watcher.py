"""Optional: auto-ingest photos dropped into data/raw while the server runs."""
import threading, time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import config


class _Handler(FileSystemEventHandler):
    def __init__(self, library):
        self.library, self.timer = library, None

    def on_created(self, event):
        if event.is_directory or not event.src_path.lower().endswith(config.IMAGE_EXTS):
            return
        # debounce: wait until a batch copy has settled, then ingest once
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(3.0, self.library.ingest_all)
        self.timer.daemon = True
        self.timer.start()

    on_moved = on_created


def start(library):
    obs = Observer()
    obs.schedule(_Handler(library), config.RAW_DIR, recursive=False)
    obs.daemon = True
    obs.start()
    return obs
