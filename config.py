"""Central configuration. Override anything with environment variables or a .env file."""
import os

# The text-embedding library loads TensorFlow if it happens to be installed, which only adds
# startup time and log noise: this app uses PyTorch. Must be set before transformers is imported.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:  # optional: read settings such as GEMINI_API_KEY from a .env file next to this one
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass


def _flag(name, default):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


# ---------- paths ----------
DATA_DIR = os.environ.get("PHOTO_DATA_DIR", os.path.join(BASE_DIR, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw")              # put your original photos here
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")  # web-sized copies are written here
EMBEDDINGS_DIR = os.environ.get("PHOTO_EMBEDDINGS_DIR", os.path.join(BASE_DIR, "embeddings"))
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "clip_embeddings.pt")
TEXT_EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "text_embeddings.npz")
DB_PATH = os.environ.get("PHOTO_DB_PATH", os.path.join(BASE_DIR, "metadata.db"))
CHAT_DB_PATH = os.environ.get("PHOTO_CHAT_DB_PATH", os.path.join(BASE_DIR, "chat_memory.db"))

# ---------- gallery ----------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
PROCESSED_MAX_SIDE = 900        # longest side of the copies shown in the browser
CLIP_MODEL = "ViT-B/32"
NUM_ALBUMS = 6
SEARCH_TOP_K = 30
MAX_UPLOAD_MB = 10
GEOCODE = _flag("PHOTO_GEOCODE", "1")        # set PHOTO_GEOCODE=0 to skip reverse geocoding
WATCH_FOLDER = _flag("PHOTO_WATCH", "1")     # auto-ingest new files dropped in data/raw

# ---------- AI layer ----------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")               # chat agent
GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")  # photo descriptions
LLM_ENABLED = bool(GEMINI_API_KEY)

# Who writes the photo descriptions:
#   auto   -> Gemini if a key is set, otherwise the offline CLIP tagger
#   gemini -> always Gemini (photos are sent to Google)
#   clip   -> always offline, nothing leaves your machine
DESCRIBER = os.environ.get("DESCRIBER", "auto").strip().lower()
AUTO_ENRICH = _flag("AUTO_ENRICH", "1")               # describe new photos in the background
DESCRIBE_DELAY_S = float(os.environ.get("DESCRIBE_DELAY_S", "4.0"))  # pause between Gemini calls
TEXT_EMBED_MODEL = os.environ.get("TEXT_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---------- voice questions ----------
VOICE_ENGINE = os.environ.get("VOICE_ENGINE", "auto").strip().lower()   # auto | whisper | browser | off
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")                 # tiny | base | small (bigger = slower, better)
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "")               # e.g. "en"; empty = detect
MAX_AUDIO_MB = 8

RRF_K = 60                      # reciprocal rank fusion constant
DUPLICATE_THRESHOLD = 0.95      # CLIP cosine similarity above which two photos count as near-duplicates
AGENT_MAX_STEPS = 8             # max tool rounds per user message
CHAT_HISTORY_MESSAGES = 30      # how many past messages are sent to the LLM

for _d in (RAW_DIR, PROCESSED_DIR, EMBEDDINGS_DIR):
    os.makedirs(_d, exist_ok=True)
