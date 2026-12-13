# Visual Diary

**An agentic multimodal RAG assistant for your photo library.** Search the way you remember (by text, image or voice), then talk to it: *"a dog playing in the park"* → *"only the outdoor ones"* → *"save these as an album"*.

[![tests](https://github.com/Kmann22/ai_photo_gallery/actions/workflows/tests.yml/badge.svg)](https://github.com/Kmann22/ai_photo_gallery/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Ask AI: the agent finds photos and asks before saving an album](docs/screenshots/ask_approval.jpg)

Each photo is indexed two ways: **CLIP vectors** for how it looks, and **Gemini-written structured descriptions** for what's in it. A **LangGraph agent** picks between semantic search and exact SQL filters, answers only from what it retrieved, remembers the conversation, and **asks for approval** before it changes anything.

## Results

Measured on 1,000 COCO val2017 photos and 60 queries, with the correct answers taken from COCO's annotations. Laptop CPU, no GPU.

| Retrieval | P@10 | R@10 | nDCG@10 | MRR |
|---|---|---|---|---|
| CLIP only (baseline) | 0.485 | 0.278 | 0.533 | 0.713 |
| Descriptions only | 0.585 | 0.352 | **0.648** | **0.880** |
| **Hybrid (CLIP + descriptions, RRF)** | **0.590** | 0.344 | 0.642 | 0.818 |

- **+20% nDCG@10 and +15% MRR** for hybrid search over CLIP alone.
- **+47% on two-object queries** ("a dog and a frisbee"): nDCG@10 0.306 → 0.449. CLIP is weakest here; the description's object list fixes it.
- **Description quality is what matters.** With offline CLIP-made descriptions, hybrid *dropped* to 0.427. With Gemini descriptions it rose to 0.642. Same code, better index.

| nDCG@10 by query type | Queries | CLIP | Descriptions | Hybrid |
|---|---|---|---|---|
| Object | 30 | 0.674 | **0.820** | 0.774 |
| Pair | 15 | 0.306 | 0.432 | **0.449** |
| Person | 10 | 0.416 | 0.476 | **0.499** |
| Counting | 5 | 0.600 | 0.612 | **0.720** |

| Speed (1,000 photos, CPU) | p50 | p95 |
|---|---|---|
| Hybrid search, end to end | **134 ms** | 166 ms |
| CLIP query encoding | 112 ms | 144 ms |
| Description index search | 20 ms | 33 ms |
| FAISS lookup (top 30) | **0.19 ms** | 0.36 ms |
| FAISS at 10k / 100k vectors | 2.3 ms / 20.5 ms | 2.9 ms / 24.8 ms |

| Agent (Gemini 3.5 Flash-Lite, 14 scripted conversations) | Result |
|---|---|
| Task success | **14 / 14** |
| Correct tool chosen | 20 / 20 |
| Follow-ups refine the previous results | 4 / 4 |
| Approval card shown when (and only when) needed | 8 / 8 |
| Numbers in replies match tool results | 8 / 8 |
| Albums created without approval | **0** |
| Turn latency | 1.4 s p50 |

## Screenshots

| Memories | Explore |
|---|---|
| ![Home carousel](docs/screenshots/home.jpg) | ![Explore with filters](docs/screenshots/explore.jpg) |
| **Photo** | **Album** |
| ![Photo page with AI description](docs/screenshots/photo.jpg) | ![Album mosaic](docs/screenshots/album.jpg) |
| **Logbook** | **Light mode** |
| ![Logbook with AI status and tool log](docs/screenshots/logbook.jpg) | ![Light theme](docs/screenshots/home_light.jpg) |

<p align="center">
  <img src="docs/screenshots/phone_home.jpg" width="260" alt="Phone: home">
  <img src="docs/screenshots/phone_ask.jpg" width="260" alt="Phone: Ask AI">
</p>

<sub>Screenshots use 128 sample COCO photos with demo dates and places. Run `python -m tools.screenshots` to capture your own.</sub>

## Features

**Search and browse**
- **Text, image and voice queries.** Type a memory, upload a photo to find look-alikes, or ask out loud (local Whisper, or the browser's speech recognition).
- **Memories:** a 3D carousel of recent photos.
- **Explore:** a year timeline with filters for indoor/outdoor, people and place (EXIF GPS → OpenStreetMap).
- **Albums:** smart albums clustered by content, plus albums you save with the assistant. Mosaic view and slideshow.
- **Photo page:** AI description, tags, scene, setting, people, mood, similar photos, add to album.
- **Logbook:** library stats, AI status, description progress, and success rate and latency for every agent tool.
- **Auto-indexing:** drop photos into `data/raw/` while the app runs (Watchdog).
- Dark and light themes, phone-friendly layout.

**AI layer**
- **Structured descriptions.** Gemini vision returns schema-constrained JSON (description, objects, activities, scene, setting, people count, mood). Without a key, an offline CLIP zero-shot tagger fills the same fields.
- **Hybrid retrieval.** CLIP ranking and description ranking (MiniLM + FAISS) merged with reciprocal rank fusion, plus exact SQLite filters.
- **Agentic RAG.** Gemini function calling over 7 Python tools; answers are grounded in the top 12 retrieved descriptions.
- **Memory.** Follow-ups refine the last results; conversations survive restarts (LangGraph SQLite checkpointer).
- **Human in the loop.** `create_album` is validated, then pauses with `interrupt()` until you approve.
- **Reliability.** Quota-aware retries, resumable description runs, a fallback answer built from tool results when the model returns nothing, and a no-key mode.

## How it works

### Indexing a photo

```mermaid
flowchart LR
    A[Photo in data/raw] --> B[Ingest: EXIF date + GPS, place name, 900px copy]
    B --> C[CLIP image vector]
    B --> D[(metadata.db)]
    C --> E[(clip_embeddings.pt)]
    B -. background .-> F[Describe: Gemini JSON or offline CLIP]
    F --> D
    F --> G[MiniLM text vector]
    G --> H[(text_embeddings.npz)]
```

Ingest is immediate, so a new photo is searchable by CLIP within seconds. Descriptions run in a background thread because they're slow and rate-limited. Only changed descriptions are re-embedded (content hashes).

### Answering a question

```mermaid
flowchart TD
    U[You: text, voice or image] --> APP[Flask app]
    APP -->|Search page| S[Hybrid search]
    APP -->|Ask AI| AG[LangGraph agent + Gemini]
    AG -->|function call| T[7 Python tools]
    T --> S
    T --> F[SQL filters]
    S --> R[Top results + descriptions]
    F --> R
    R --> AG
    AG -->|create_album| AP{Approval card}
    AP -->|approved| DB[(metadata.db)]
    AG --> M[(chat_memory.db)]
    AG --> ANS[Answer grounded in retrieved photos]
```

| Tool | What it runs |
|---|---|
| `search_photos` | Hybrid search: CLIP + description index, fused with RRF |
| `filter_photos` | Exact SQL: year, date range, place, indoor/outdoor, people count |
| `find_similar_photos` | FAISS nearest neighbours of a photo |
| `find_duplicates` | Near-identical groups (cosine ≥ 0.95) |
| `get_photo_details` | Facts and description for one photo |
| `describe_collection` | Counts by year, place, setting, scene and object |
| `create_album` | Writes an album, **only after you approve** |

**Design rules**
- The LLM decides and the tools act. The model never touches the database directly, and there is no delete tool.
- CLIP and text vectors stay in separate spaces; only their *ranks* are fused.
- Dates, places and indoor/outdoor are exact SQL filters, not vector search.
- Anything that changes data needs approval.
- Every claim above is measured with the scripts in `tools/`.

## Tech stack

| Layer | Technology |
|---|---|
| App | Flask, Jinja templates, vanilla JS and CSS |
| Image understanding | CLIP ViT-B/32 |
| Descriptions | Gemini vision, structured output (`google-genai`) |
| Text embeddings | Sentence Transformers `all-MiniLM-L6-v2` |
| Vector search | FAISS `IndexFlatIP` (exact cosine) |
| Data | SQLite |
| Agent | LangGraph + Gemini function calling (no LangChain) |
| Voice | faster-whisper or the Web Speech API |
| Ingestion | Watchdog, Pillow (EXIF), geopy (OpenStreetMap) |
| Testing | pytest, custom evaluation scripts |

## Quick start

Python 3.10+ and Git (CLIP installs from GitHub). A GPU is optional.

```bash
git clone https://github.com/Kmann22/ai_photo_gallery.git
cd ai_photo_gallery
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env, then add GEMINI_API_KEY (optional)
```

Put photos (`.jpg .jpeg .png .webp`, directly in the folder, no subfolders) into `data/raw/`, then:

```bash
python app.py                      # open http://127.0.0.1:5000
```

The first run downloads CLIP (~350 MB), the text model (~90 MB) and, if installed, Whisper (~140 MB). It then indexes your photos and describes them in the background (progress on the Logbook page). To start fresh, delete `metadata.db`, `chat_memory.db` and `embeddings/`.

No photos to hand? The evaluation step below downloads 1,000 COCO images for you.

## API keys and privacy

| Service | Key? | Used for |
|---|---|---|
| Gemini API | `GEMINI_API_KEY`, free from [Google AI Studio](https://aistudio.google.com/apikey) | Assistant chat and photo descriptions |
| CLIP, Sentence Transformers, Whisper | No, run locally | Embeddings, speech-to-text |
| OpenStreetMap Nominatim | No (1 request/s) | GPS → place names |

- **Without a key** everything except the chat works; the assistant falls back to a plain hybrid search.
- **`DESCRIBER=auto` or `gemini`** sends 900px copies of your photos to Google to be described. **`DESCRIBER=clip`** keeps everything on your machine.
- **Your library never goes to Git.** Photos, `metadata.db`, `chat_memory.db`, `embeddings/` and `.env` are all git-ignored.
- **Free-tier limits.** Gemini's free tier has per-minute and daily quotas. The app waits on per-minute limits and stops cleanly on daily ones; rerun later and it continues where it stopped.

## Reproduce the evaluation

**1. Retrieval quality (COCO)**

COCO's human annotations say which objects and how many people are in each image, so the right answers for "a dog and a frisbee" are already known.

```bash
python -m tools.build_coco_eval --download --n 1000   # annotations once (~250 MB) + only the chosen images
python ingest.py                                      # index + describe (set DESCRIBER=clip in .env for the baseline)
python -m tools.evaluate --k 10
python enrich.py --describer gemini --upgrade         # upgrade to Gemini descriptions (resumable)
python -m tools.evaluate --k 10
```

Query types: `object`, `pair`, `person` (a person with an object) and `counting`.

**2. Latency and scale**

```bash
python -m tools.latency --scale          # add --http to time the full /search request
```

**3. The agent**

```bash
python -m tools.agent_eval --pause 5     # --repeat 3 for consistency, --fake to test the harness without a key
```

**4. Exact filters**

```bash
pip install pytest && pytest -q tests
```

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Pages and JSON API |
| `library.py` | Ingestion, CLIP + FAISS, smart albums, hybrid search (RRF), duplicates, enrichment |
| `describer.py`, `text_index.py` | Photo descriptions (Gemini or offline) and their search index |
| `agent/` | `graph.py` (agent → tools → approval), `tools.py`, `llm.py` (Gemini adapter), `__init__.py` (service) |
| `db.py` | SQLite: metadata, descriptions, albums, tool-call log |
| `quota.py` | Gemini rate-limit detection and retry timing |
| `voice.py` | Local Whisper speech-to-text |
| `templates/`, `static/` | UI: dark/light design system, 3D carousel, chat, voice |
| `tools/` | `build_coco_eval.py`, `evaluate.py`, `latency.py`, `agent_eval.py`, `screenshots.py` |
| `eval/` | Agent test cases and an example query file |
| `tests/` | Exact-filter unit tests (run in CI) |
| `ingest.py`, `enrich.py`, `watcher.py` | Command-line indexing, description and folder watching |

## Limitations and next steps

- **No reranker yet.** Descriptions alone beat hybrid on MRR, so a cross-encoder over the top 50 is the next experiment.
- **Equal-weight fusion.** Weighting the description ranking higher should help single-object queries.
- **Prompt injection.** Text written inside a photo can end up in its description; descriptions should be fenced as data in the prompt.
- **Exact search.** Fine to about 100k photos (20 ms); beyond that, switch FAISS to IVF or HNSW.
- **Single user.** Albums and chats aren't separated per user, so a public demo would need a read-only mode and rate limits.

## Credits and license

- Evaluation and screenshot photos: [COCO](https://cocodataset.org) (annotations CC BY 4.0; images under their Flickr licenses). No images are included in this repo.
- Models: [CLIP](https://github.com/openai/CLIP), [Sentence Transformers](https://www.sbert.net), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), Gemini.
- Fonts: Archivo and Inter (SIL Open Font License), see `static/fonts/LICENSE.txt`.

Code: MIT License.
