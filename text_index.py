"""Semantic index over the photo descriptions (the "R" in RAG).

Each photo's description, objects, activities, scene, place and year become one short document,
embedded with a Sentence Transformers model and searched with FAISS (inner product on normalised vectors).
This index is kept separate from CLIP: the two models produce vectors in different spaces,
so only their rankings are combined (see Library.search_hybrid), never the raw vectors.
"""
import hashlib
import os
import threading

import numpy as np

import config

_model = None
_model_lock = threading.Lock()


def _encoder():
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(config.TEXT_EMBED_MODEL, device="cpu")
    return _model


def encode(texts):
    vecs = _encoder().encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype="float32")


def document_for(row):
    """The text that represents one photo in the index."""
    parts = [row.get("description") or ""]
    if row.get("objects"):
        parts.append("Objects: " + ", ".join(row["objects"]))
    if row.get("activities"):
        parts.append("Activities: " + ", ".join(row["activities"]))
    if row.get("scene"):
        parts.append(f"Scene: {row['scene']}")
    if row.get("setting") and row["setting"] != "unknown":
        parts.append(f"Setting: {row['setting']}")
    if row.get("mood"):
        parts.append(f"Mood: {row['mood']}")
    if row.get("place"):
        parts.append(f"Place: {row['place']}")
    if row.get("year"):
        parts.append(f"Year: {row['year']}")
    return ". ".join(p for p in parts if p)


class TextIndex:
    def __init__(self):
        self.lock = threading.RLock()
        self.names, self.hashes, self.matrix, self.index = [], [], None, None
        self._load()

    def __len__(self):
        return len(self.names)

    def _load(self):
        if not os.path.exists(config.TEXT_EMBEDDINGS_FILE):
            return
        try:
            data = np.load(config.TEXT_EMBEDDINGS_FILE, allow_pickle=False)
            self.names, self.hashes = list(data["names"]), list(data["hashes"])
            self.matrix = data["vectors"].astype("float32")
            self._build_faiss()
        except Exception as e:
            print(f"Could not read text index ({e}); it will be rebuilt.")
            self.names, self.hashes, self.matrix = [], [], None

    def _build_faiss(self):
        import faiss
        self.index = None
        if self.matrix is not None and len(self.names):
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)

    def rebuild(self, rows):
        """rows: {filename: photo_row}. Only re-embeds documents whose text changed."""
        docs = {fn: document_for(r) for fn, r in rows.items() if r.get("description")}
        if not docs:
            return 0
        with self.lock:
            old = {n: (h, self.matrix[i]) for i, (n, h) in enumerate(zip(self.names, self.hashes))} \
                if self.matrix is not None else {}
            names = sorted(docs)
            hashes = [hashlib.sha1(docs[n].encode()).hexdigest() for n in names]
            todo = [i for i, (n, h) in enumerate(zip(names, hashes)) if n not in old or old[n][0] != h]
            fresh = encode([docs[names[i]] for i in todo]) if todo else None
            dim = fresh.shape[1] if fresh is not None else next(iter(old.values()))[1].shape[0]
            mat = np.zeros((len(names), dim), dtype="float32")
            fresh_pos = {i: k for k, i in enumerate(todo)}
            for i, n in enumerate(names):
                mat[i] = fresh[fresh_pos[i]] if i in fresh_pos else old[n][1]
            self.names, self.hashes, self.matrix = names, hashes, mat
            self._build_faiss()
            tmp = config.TEXT_EMBEDDINGS_FILE + ".tmp.npz"
            np.savez(tmp, names=np.array(names), hashes=np.array(hashes), vectors=mat)
            os.replace(tmp, config.TEXT_EMBEDDINGS_FILE)
            return len(todo)

    def search(self, query, top_k=50, within=None):
        """-> [(filename, cosine score)], best first. `within` limits the search to a set of filenames."""
        with self.lock:
            if self.index is None or not self.names:
                return []
            q = encode([query])[0]
            if within is None:
                k = min(top_k, len(self.names))
                scores, idx = self.index.search(q.reshape(1, -1), k)
                return [(self.names[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
            keep = set(within)
            pos = [i for i, n in enumerate(self.names) if n in keep]
            if not pos:
                return []
            scores = self.matrix[pos] @ q
            order = np.argsort(-scores)[:top_k]
            return [(self.names[pos[j]], float(scores[j])) for j in order]
