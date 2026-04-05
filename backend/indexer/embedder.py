import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into vectors.

        Returns an (N, D) float32 ndarray.
        """
        if not texts:
            return np.empty((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        embeddings = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns a (1, D) float32 ndarray."""
        return self.embed([query])

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()
