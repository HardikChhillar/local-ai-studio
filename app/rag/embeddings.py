"""Local embeddings. 'Embedding model' != 'chat model':
the embedder turns text into vectors so we can find similar meaning;
the chat model (DeepSeek) writes the answer."""
import re
import zlib
from typing import Protocol

import numpy as np

from app.config import Settings


class EmbedderUnavailable(RuntimeError):
    pass


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise EmbedderUnavailable(
                    "sentence-transformers is not installed. Run: pip install sentence-transformers") from e
            try:
                self._model = SentenceTransformer(self.name)  # downloads once, then cached offline
            except Exception as e:  # network / bad name
                raise EmbedderUnavailable(f"Could not load embedding model '{self.name}': {e}") from e
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._load().encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


_STOP = {"the", "of", "and", "for", "to", "in", "on", "with", "a", "an", "at", "by", "is", "what", "are"}


class HashingEmbedder:
    """Bag-of-words hashing. NOT semantic. Exists so tests run without downloading a model."""
    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in (x for x in re.findall(r"[a-z0-9]+", t.lower()) if x not in _STOP):
                tok = tok[:-1] if len(tok) > 3 and tok.endswith("s") else tok
                out[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_backend == "hashing":
        return HashingEmbedder()
    if s.embedding_backend == "sentence-transformers":
        return SentenceTransformerEmbedder(s.embedding_model)
    raise ValueError(f"Unknown EMBEDDING_BACKEND '{s.embedding_backend}'")
