"""
SafeRAG - Vector Index Builder

Builds and manages FAISS / ChromaDB vector indices for document chunks.
"""

import json
import pickle
from pathlib import Path
from dataclasses import dataclass
import numpy as np


@dataclass
class SearchResult:
    """A single search result."""
    chunk_id: int
    text: str
    score: float           # fused / final similarity (higher = more similar)
    section_heading: str = ""
    source_file: str = ""
    dense_score: float = 0.0   # raw dense (vector) similarity
    bm25_score: float = 0.0    # normalized BM25 lexical score


class VectorIndex:
    """
    Wrapper around FAISS for vector similarity search.

    Usage:
        index = VectorIndex(dimension=512, metric="cosine")
        index.add(vectors, metadata_list)
        index.save("faiss_index/")
        index.load("faiss_index/")
        results = index.search(query_vector, top_k=5)
    """

    def __init__(
        self,
        dimension: int = 512,
        metric: str = "cosine",
        index_type: str = "Flat",
        nlist: int = 16,
        m: int = 32,
        nbits: int = 8,
    ):
        """
        Args:
            dimension: Embedding vector dimension.
            metric: "cosine", "l2", or "ip" (inner product).
            index_type: "Flat", "IVFFlat", or "IVFPQ".
            nlist: Number of coarse quantizer cells (IVF types).
            m: Number of sub-quantizers (IVFPQ, must divide dimension).
            nbits: Bits per sub-vector (IVFPQ).
        """
        self.dimension = dimension
        self.metric = metric
        self.index_type = index_type
        self.nlist = nlist
        self.m = m
        self.nbits = nbits

        self._index = None
        self._metadata: list[dict] = []
        self.is_built = False

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        if self._index is not None:
            return self._index.ntotal
        return len(self._metadata)

    def build(
        self,
        vectors: np.ndarray,
        metadata: list[dict],
    ):
        """
        Build the FAISS index from vectors and metadata.

        Args:
            vectors: numpy array of shape (N, dimension), already normalized
                     if using cosine/IP metric.
            metadata: List of dicts with chunk info (id, text, section_heading, etc.).
        """
        import faiss

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.shape[0] == 0:
            raise ValueError("Empty vector array — nothing to index.")

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, "
                f"got {vectors.shape[1]}"
            )

        # Build the index
        if self.index_type == "Flat":
            self._index = faiss.IndexFlatIP(self.dimension)  # always inner product
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(self.dimension)
            self._index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            self._index.train(vectors)
        elif self.index_type == "IVFPQ":
            quantizer = faiss.IndexFlatIP(self.dimension)
            self._index = faiss.IndexIVFPQ(
                quantizer, self.dimension, self.nlist, self.m, self.nbits
            )
            self._index.train(vectors)
        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")

        self._index.add(vectors)
        self._metadata = list(metadata)
        self.is_built = True

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        threshold: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search for the top_k most similar vectors.

        Args:
            query_vector: Query embedding of shape (dimension,).
            top_k: Number of results to return.
            threshold: Minimum similarity score (cosine). Results below
                       this are discarded.

        Returns:
            List of SearchResult, sorted by score descending.
        """
        if not self.is_built or self._index is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")

        query = np.asarray([query_vector], dtype=np.float32)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            if score < threshold:
                continue
            meta = self._metadata[idx]
            results.append(SearchResult(
                chunk_id=meta.get("id", int(idx)),
                text=meta.get("text", ""),
                score=float(score),
                section_heading=meta.get("section_heading", ""),
                source_file=meta.get("source_file", ""),
            ))

        return results

    def save(self, directory: str | Path):
        """Save the index and metadata to disk."""
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if self._index is not None:
            faiss.write_index(self._index, str(directory / "index.faiss"))

        with open(directory / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

        # Save config
        config = {
            "dimension": self.dimension,
            "metric": self.metric,
            "index_type": self.index_type,
            "nlist": self.nlist,
            "m": self.m,
            "nbits": self.nbits,
            "size": self.size,
        }
        with open(directory / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        """Load an index from disk."""
        import faiss

        directory = Path(directory)

        # Load config
        with open(directory / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        instance = cls(
            dimension=config["dimension"],
            metric=config["metric"],
            index_type=config["index_type"],
            nlist=config.get("nlist", 16),
            m=config.get("m", 32),
            nbits=config.get("nbits", 8),
        )

        instance._index = faiss.read_index(str(directory / "index.faiss"))

        with open(directory / "metadata.json", "r", encoding="utf-8") as f:
            instance._metadata = json.load(f)

        instance.is_built = True
        return instance

    def get_chunk_text(self, chunk_id: int) -> str | None:
        """Retrieve chunk text by ID."""
        for meta in self._metadata:
            if meta.get("id") == chunk_id:
                return meta.get("text")
        return None
