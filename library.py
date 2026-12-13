"""The photo library: ingestion, CLIP embeddings, FAISS search, album clustering,
plus the AI layer: description enrichment, the text index and hybrid retrieval.
One thread-safe object shared by the web app, the watcher, the agent tools and the CLI."""
import os
import threading
import time

import numpy as np
import torch
import faiss
from PIL import Image, ImageOps

import config, db, exif_utils, clip_engine, quota
from text_index import TextIndex

CONCEPTS = ["Nature", "People", "Architecture", "Animals", "Food", "Sports",
            "Art", "Technology", "Beach", "Mountains", "Vehicles", "Night Sky"]


class Library:
    def __init__(self):
        self.lock = threading.RLock()
        self.vectors = {}        # filename -> float32 (512,)
        self.index = None
        self.names = []
        self.pos = {}            # filename -> row in the FAISS index
        self.albums = {}
        self.text = TextIndex()
        self.enrich_status = {"running": False, "done": 0, "total": 0, "source": None, "error": None}
        self._enrich_lock = threading.Lock()
        self._load_embeddings()
        self._rebuild()

    # ---------- embeddings persistence ----------
    def _load_embeddings(self):
        if not os.path.exists(config.EMBEDDINGS_FILE):
            return
        try:
            data = torch.load(config.EMBEDDINGS_FILE, map_location="cpu", weights_only=True)
            for k, v in data.items():
                self.vectors[k] = np.asarray(v, dtype="float32").reshape(-1)
        except Exception as e:
            print(f"Could not read embeddings file ({e}); starting empty.")

    def _save_embeddings(self):
        tmp = config.EMBEDDINGS_FILE + ".tmp"
        torch.save({k: torch.from_numpy(v).unsqueeze(0) for k, v in self.vectors.items()}, tmp)
        os.replace(tmp, config.EMBEDDINGS_FILE)  # atomic: never leaves a half-written file

    # ---------- index + albums ----------
    def _rebuild(self):
        with self.lock:
            self.names = [n for n in self.vectors if os.path.exists(os.path.join(config.PROCESSED_DIR, n))]
            self.pos = {n: i for i, n in enumerate(self.names)}
            if not self.names:
                self.index, self.albums, self.matrix = None, {}, None
                return
            self.matrix = np.stack([self.vectors[n] for n in self.names]).astype("float32")
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
            self.albums = self._cluster(self.matrix)

    def _cluster(self, mat):
        from sklearn.cluster import AgglomerativeClustering
        k = min(config.NUM_ALBUMS, len(self.names))
        if k < 2:
            return {"All photos": list(self.names)}
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(mat)
        try:
            concepts = clip_engine.encode_text(CONCEPTS)
        except Exception as e:
            print(f"Album naming skipped ({e})")
            concepts = None
        albums = {}
        for c in range(k):
            members = [self.names[i] for i, l in enumerate(labels) if l == c]
            if not members:
                continue
            if concepts is not None:
                centre = mat[labels == c].mean(axis=0)
                title = CONCEPTS[int((concepts @ (centre / np.linalg.norm(centre))).argmax())]
            else:
                title = f"Album {c + 1}"
            base, n = title, 2
            while title in albums:
                title, n = f"{base} {n}", n + 1
            albums[title] = members
        return albums

    def has(self, filename):
        return filename in self.pos

    # ---------- CLIP search ----------
    def _search(self, vec, top_k, within=None):
        with self.lock:
            if self.index is None:
                return []
            vec = np.asarray(vec, dtype="float32").reshape(-1)
            if within is not None:
                rows = [self.pos[n] for n in within if n in self.pos]
                if not rows:
                    return []
                scores = self.matrix[rows] @ vec
                order = np.argsort(-scores)[:top_k]
                return [(self.names[rows[j]], float(scores[j])) for j in order]
            scores, idx = self.index.search(vec.reshape(1, -1), min(top_k, len(self.names)))
            return [(self.names[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def search_text(self, query, top_k=config.SEARCH_TOP_K, within=None):
        """CLIP text-to-image search (the original search)."""
        return self._search(clip_engine.encode_text([query])[0], top_k, within)

    def search_image(self, file_obj, top_k=config.SEARCH_TOP_K):
        img = ImageOps.exif_transpose(Image.open(file_obj))
        return self._search(clip_engine.encode_image(img), top_k)

    def find_similar(self, filename, top_k=12, within=None):
        """Photos that look like an indexed photo (excluding the photo itself)."""
        if filename not in self.vectors:
            return []
        hits = self._search(self.vectors[filename], top_k + 1, within)
        return [(n, s) for n, s in hits if n != filename][:top_k]

    # ---------- AI layer: text + hybrid search ----------
    def search_descriptions(self, query, top_k=config.SEARCH_TOP_K, within=None):
        """Semantic search over the generated descriptions only."""
        return self.text.search(query, top_k, within)

    def search_hybrid(self, query, top_k=config.SEARCH_TOP_K, within=None):
        """CLIP ranking + description ranking, merged with reciprocal rank fusion.

        RRF uses ranks, not scores, so the two models never have to share a vector space:
            score(photo) = sum over rankers of 1 / (k + rank)
        Returns [(filename, rrf_score, {"clip": rank|None, "text": rank|None, "clip_sim": float})].
        """
        depth = max(top_k * 4, 100)
        clip_hits = self.search_text(query, depth, within)
        text_hits = self.search_descriptions(query, depth, within) if len(self.text) else []
        fused, info = {}, {}
        for rank, (n, s) in enumerate(clip_hits, 1):
            fused[n] = fused.get(n, 0.0) + 1.0 / (config.RRF_K + rank)
            info.setdefault(n, {"clip": None, "text": None, "clip_sim": None}).update(clip=rank, clip_sim=round(s, 4))
        for rank, (n, s) in enumerate(text_hits, 1):
            if n not in self.pos:
                continue
            fused[n] = fused.get(n, 0.0) + 1.0 / (config.RRF_K + rank)
            info.setdefault(n, {"clip": None, "text": None, "clip_sim": None})["text"] = rank
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        return [(n, round(s, 5), info[n]) for n, s in ranked]

    def find_duplicates(self, within=None, threshold=config.DUPLICATE_THRESHOLD, max_photos=4000):
        """Groups of near-identical photos by CLIP cosine similarity (union-find over pairs above threshold)."""
        with self.lock:
            names = [n for n in (within if within is not None else self.names) if n in self.pos][:max_photos]
            if len(names) < 2:
                return []
            mat = self.matrix[[self.pos[n] for n in names]]
            sims = mat @ mat.T
        parent = list(range(len(names)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        ii, jj = np.where(np.triu(sims, k=1) >= threshold)
        for i, j in zip(ii, jj):
            parent[find(i)] = find(j)
        groups = {}
        for i in range(len(names)):
            groups.setdefault(find(i), []).append(i)
        out = []
        for members in groups.values():
            if len(members) > 1:
                sub = sims[np.ix_(members, members)]
                out.append({"photos": [names[i] for i in members],
                            "min_similarity": round(float(sub[np.triu_indices(len(members), 1)].min()), 4)})
        return sorted(out, key=lambda g: -len(g["photos"]))

    # ---------- AI layer: enrichment ----------
    def enrich(self, limit=None, describer=None, upgrade=False, progress=True):
        """Describe photos that have no description yet, then refresh the text index.
        upgrade=True also re-describes photos that only have an offline CLIP description (when using Gemini)."""
        import describer as describer_mod
        if not self._enrich_lock.acquire(blocking=False):
            return 0
        st = self.enrich_status
        try:
            d = describer or describer_mod.make_describer()
            sources = db.description_sources()
            todo = [n for n in self.names
                    if n not in sources or (upgrade and d.source == "gemini" and sources[n] == "clip")]
            if limit:
                todo = todo[:limit]
            st.update(running=True, done=0, total=len(todo), source=d.source, error=None)
            failures_in_a_row, saved = 0, 0
            for n in todo:
                try:
                    desc = d.describe(n, os.path.join(config.PROCESSED_DIR, n), self.vectors.get(n))
                    db.save_description(n, desc, d.source)
                    failures_in_a_row = 0
                    saved += 1
                except quota.QuotaExhausted as e:
                    st["error"] = f"Stopped after describing {saved} photos: {e}"
                    print(st["error"])
                    break
                except Exception as e:
                    failures_in_a_row += 1
                    st["error"] = f"{n}: {e}"
                    print(f"Description failed for {n}: {e}")
                    if getattr(e, "code", None) in (401, 403) or failures_in_a_row >= 5:
                        st["error"] = f"Stopped after {failures_in_a_row} failures in a row. Last error: {e}"
                        print(st["error"])
                        break
                st["done"] += 1
                if progress and st["done"] % 25 == 0:
                    print(f"Described {st['done']}/{st['total']} photos ({d.source})")
                if d.source == "gemini" and config.DESCRIBE_DELAY_S:
                    time.sleep(config.DESCRIBE_DELAY_S)
            changed = self.text.rebuild(db.photo_rows(self.names))
            print(f"Enrichment: {saved} described, text index has {len(self.text)} documents ({changed} re-embedded)")
            return saved
        except Exception as e:
            st["error"] = str(e)
            print(f"Enrichment stopped: {e}")
            return 0
        finally:
            st["running"] = False
            self._enrich_lock.release()

    def enrich_in_background(self, **kw):
        t = threading.Thread(target=self.enrich, kwargs=kw, daemon=True)
        t.start()
        return t

    # ---------- ingestion ----------
    def _is_done(self, filename):
        return (db.has_photo(filename) and filename in self.vectors
                and os.path.exists(os.path.join(config.PROCESSED_DIR, filename)))

    def ingest_file(self, path):
        """Process one photo. Returns True if anything new was added. Does not rebuild the index."""
        filename = os.path.basename(path)
        if not filename.lower().endswith(config.IMAGE_EXTS) or self._is_done(filename):
            return False
        try:
            with Image.open(path) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
        except Exception as e:
            print(f"Skipping unreadable image {filename}: {e}")
            return False

        if not db.has_photo(filename):
            base, exif_ifd, gps = exif_utils.read_exif(path)
            y, m, d = exif_utils.get_date(path, base, exif_ifd)
            place = exif_utils.get_location(*exif_utils.get_gps(gps))
            db.add_photo(filename, y, m, d, place)

        thumb = img.copy()
        thumb.thumbnail((config.PROCESSED_MAX_SIDE, config.PROCESSED_MAX_SIDE))
        thumb.save(os.path.join(config.PROCESSED_DIR, filename), quality=88)

        if filename not in self.vectors:
            self.vectors[filename] = clip_engine.encode_image(img)
        print(f"Processed {filename}")
        return True

    def ingest_all(self, enrich_background=True):
        """Scan data/raw, process anything new, save once, rebuild index + albums,
        then (optionally) describe new photos in a background thread."""
        with self.lock:
            added = 0
            for fn in sorted(os.listdir(config.RAW_DIR)):
                p = os.path.join(config.RAW_DIR, fn)
                if os.path.isfile(p):
                    added += self.ingest_file(p)
            if added:
                self._save_embeddings()
            self._rebuild()
            print(f"Library: {len(self.names)} photos indexed ({added} new), {len(self.albums)} albums")
        if enrich_background and config.AUTO_ENRICH:
            self.enrich_in_background()
        return added
