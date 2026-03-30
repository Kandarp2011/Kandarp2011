"""Vector Memory - Semantic search over stored text using embeddings.

Uses sentence-transformers for embedding generation and FAISS for
approximate nearest-neighbor search. Falls back to an in-memory
cosine similarity implementation if FAISS is unavailable.
"""

import logging
import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Attempt to import optional dependencies
try:
    from sentence_transformers import SentenceTransformer
    _HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    _HAS_SENTENCE_TRANSFORMERS = False
    logger.warning("VectorMemory: sentence-transformers not installed. Using keyword fallback.")

try:
    import faiss
    import numpy as np
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False
    logger.warning("VectorMemory: faiss-cpu not installed. Using in-memory cosine similarity.")

_DEFAULT_MODEL = "all-MiniLM-L6-v2"


@dataclass
class VectorEntry:
    """A single entry stored in vector memory.

    Attributes:
        id: Unique identifier for this entry.
        text: Original text that was embedded.
        metadata: Arbitrary metadata dict associated with the entry.
        embedding: Embedding vector (list of floats).
    """

    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: List[float] = field(default_factory=list)


@dataclass
class SearchResult:
    """A single result from a vector similarity search.

    Attributes:
        id: Entry ID.
        text: Original text.
        metadata: Entry metadata.
        score: Similarity score (higher = more similar).
    """

    id: str
    text: str
    metadata: Dict[str, Any]
    score: float


class VectorMemory:
    """Semantic memory store using embeddings and vector search.

    Stores text entries as embeddings, enabling semantic similarity
    search. Uses FAISS when available for efficient ANN search,
    otherwise falls back to brute-force cosine similarity.

    Attributes:
        model_name: Name of the sentence-transformers model to use.
        entries: Dict mapping entry ID to VectorEntry.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        embedding_dim: int = 384,
    ):
        """Initialize VectorMemory.

        Args:
            model_name: SentenceTransformer model name.
                        Default: 'all-MiniLM-L6-v2' (384-dim, fast).
            embedding_dim: Expected embedding dimensionality.
        """
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.entries: Dict[str, VectorEntry] = {}
        self._id_to_faiss_idx: Dict[str, int] = {}
        self._faiss_idx_to_id: Dict[int, str] = {}
        self._next_idx: int = 0

        self._model = None
        self._index = None

        self._initialize()

    def _initialize(self) -> None:
        """Initialize the embedding model and FAISS index."""
        if _HAS_SENTENCE_TRANSFORMERS:
            try:
                self._model = SentenceTransformer(self.model_name)
                # Update dim from model if possible
                try:
                    test_emb = self._model.encode(["test"])
                    self.embedding_dim = test_emb.shape[1]
                except Exception:
                    pass
                logger.info(f"VectorMemory: Loaded model '{self.model_name}' (dim={self.embedding_dim})")
            except Exception as e:
                logger.warning(f"VectorMemory: Could not load model: {e}")
                self._model = None

        if _HAS_FAISS and self._model is not None:
            try:
                self._index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine with normalized vecs)
                logger.info("VectorMemory: Using FAISS IndexFlatIP for search")
            except Exception as e:
                logger.warning(f"VectorMemory: FAISS init failed: {e}")
                self._index = None

    def store(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Embed and store a text entry.

        Args:
            text: The text to embed and store.
            metadata: Optional metadata dict to associate with this entry.

        Returns:
            Entry ID string for later retrieval or deletion.
        """
        entry_id = str(uuid.uuid4())
        embedding = self._embed(text)

        entry = VectorEntry(
            id=entry_id,
            text=text,
            metadata=metadata or {},
            embedding=embedding,
        )
        self.entries[entry_id] = entry

        if self._index is not None and embedding:
            import numpy as np
            vec = np.array([embedding], dtype="float32")
            faiss.normalize_L2(vec)
            self._index.add(vec)
            self._id_to_faiss_idx[entry_id] = self._next_idx
            self._faiss_idx_to_id[self._next_idx] = entry_id
            self._next_idx += 1

        logger.debug(f"VectorMemory: Stored entry {entry_id[:8]}...")
        return entry_id

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Find the most semantically similar entries to the query.

        Args:
            query: Search query text.
            top_k: Maximum number of results to return.

        Returns:
            List of SearchResult objects, ordered by descending similarity.
        """
        if not self.entries:
            return []

        query_embedding = self._embed(query)

        if self._index is not None and query_embedding:
            return self._faiss_search(query_embedding, top_k)
        else:
            return self._cosine_search(query_embedding, query, top_k)

    def _faiss_search(self, query_embedding: List[float], top_k: int) -> List[SearchResult]:
        """Search using FAISS index.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results.

        Returns:
            List of SearchResult.
        """
        import numpy as np
        vec = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(vec)

        k = min(top_k, self._next_idx)
        if k == 0:
            return []

        scores, indices = self._index.search(vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            entry_id = self._faiss_idx_to_id.get(int(idx))
            if entry_id and entry_id in self.entries:
                entry = self.entries[entry_id]
                results.append(SearchResult(
                    id=entry.id,
                    text=entry.text,
                    metadata=entry.metadata,
                    score=float(score),
                ))
        return results

    def _cosine_search(
        self,
        query_embedding: List[float],
        query_text: str,
        top_k: int,
    ) -> List[SearchResult]:
        """Brute-force cosine similarity search (fallback).

        Args:
            query_embedding: Query embedding vector (may be empty if no model).
            query_text: Raw query text for keyword fallback.
            top_k: Number of results.

        Returns:
            List of SearchResult ordered by similarity.
        """
        results = []

        for entry in self.entries.values():
            if query_embedding and entry.embedding:
                score = self._cosine_similarity(query_embedding, entry.embedding)
            else:
                # Keyword overlap fallback
                query_words = set(query_text.lower().split())
                entry_words = set(entry.text.lower().split())
                overlap = len(query_words & entry_words)
                score = overlap / max(len(query_words), 1)

            results.append(SearchResult(
                id=entry.id,
                text=entry.text,
                metadata=entry.metadata,
                score=score,
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def delete(self, entry_id: str) -> bool:
        """Remove an entry from memory.

        Note: FAISS does not support individual deletion. The entry is
        removed from the local dict but its FAISS vector slot remains.
        Rebuild the index periodically if this is a concern.

        Args:
            entry_id: ID of the entry to remove.

        Returns:
            True if found and removed.
        """
        if entry_id in self.entries:
            del self.entries[entry_id]
            return True
        return False

    def clear(self) -> None:
        """Clear all stored entries and reset the index."""
        self.entries.clear()
        self._id_to_faiss_idx.clear()
        self._faiss_idx_to_id.clear()
        self._next_idx = 0

        if self._index is not None:
            self._index.reset()

    def count(self) -> int:
        """Return the number of stored entries.

        Returns:
            Entry count.
        """
        return len(self.entries)

    def _embed(self, text: str) -> List[float]:
        """Generate an embedding for text.

        Args:
            text: Text to embed.

        Returns:
            List of floats (embedding vector), or empty list if unavailable.
        """
        if self._model is None:
            return []

        try:
            embedding = self._model.encode([text])[0]
            return embedding.tolist()
        except Exception as e:
            logger.warning(f"VectorMemory: Embedding failed: {e}")
            return []

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors.

        Args:
            a: First vector.
            b: Second vector.

        Returns:
            Cosine similarity in range [-1, 1].
        """
        if len(a) != len(b) or not a:
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    def __repr__(self) -> str:
        return (
            f"VectorMemory(entries={len(self.entries)}, "
            f"model={self.model_name}, "
            f"faiss={self._index is not None})"
        )
