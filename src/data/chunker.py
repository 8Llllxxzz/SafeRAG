"""
SafeRAG - Document Chunker

Splits parsed documents into chunks for embedding and retrieval.
Supports three strategies: fixed-size, semantic, and hierarchical.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import re

from .parser import Document


@dataclass
class Chunk:
    """A single text chunk with metadata."""
    id: int
    text: str
    char_count: int
    strategy: str                # fixed / semantic / hierarchical
    source_file: str = ""
    section_heading: str = ""    # parent section heading
    heading_level: int = 0
    chunk_index: int = 0         # position within its section

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "char_count": self.char_count,
            "strategy": self.strategy,
            "source_file": self.source_file,
            "section_heading": self.section_heading,
            "heading_level": self.heading_level,
            "chunk_index": self.chunk_index,
        }

    def __repr__(self) -> str:
        return f"Chunk(id={self.id}, chars={self.char_count}, strategy={self.strategy})"


# ============================================================================
# Strategy: Fixed-size Chunking
# ============================================================================

def chunk_fixed(
    document: Document,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """
    Fixed-size sliding window chunking. Sentence-aware: prefers to break at
    sentence boundaries (。, ！, ？) near the chunk_size limit.
    """
    chunks: list[Chunk] = []
    text = document.raw_text
    chunk_id = 0

    sections = document.sections if document.sections else [{"heading": "", "level": 0, "content": text}]

    for section in sections:
        content = section.get("content", "")
        if not content:
            # If heading-only, treat heading as content
            heading = section.get("heading", "")
            if heading:
                content = heading
            else:
                continue

        section_chunks = _fixed_window(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_file=document.filename,
            section_heading=section.get("heading", ""),
            heading_level=section.get("level", 0),
        )

        for i, chunk_text in enumerate(section_chunks):
            chunks.append(Chunk(
                id=chunk_id,
                text=chunk_text,
                char_count=len(chunk_text),
                strategy="fixed",
                source_file=document.filename,
                section_heading=section.get("heading", ""),
                heading_level=section.get("level", 0),
                chunk_index=i,
            ))
            chunk_id += 1

    return chunks


def _fixed_window(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str = "",
    section_heading: str = "",
    heading_level: int = 0,
) -> list[str]:
    """Slide a fixed-size window, preferring to break at sentence boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to break at a sentence boundary within the last 20% of the window
        if end < len(text):
            search_start = max(start, end - int(chunk_size * 0.2))
            boundary = _find_sentence_boundary(text, search_start, end)
            if boundary > 0:
                end = boundary

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        start = end - chunk_overlap if end < len(text) else len(text)
        # Prevent infinite loop on tiny overlap
        if start <= 0:
            start = end

    return chunks


def _find_sentence_boundary(text: str, search_start: int, search_end: int) -> int:
    """Find the best sentence boundary position looking backwards from search_end."""
    sentence_breaks = r"[。！？\.\!\?\n]"
    for i in range(search_end, search_start, -1):
        if re.match(sentence_breaks, text[i - 1:i]):
            return i
    return -1


# ============================================================================
# Strategy: Semantic Chunking
# ============================================================================

def chunk_semantic(
    document: Document,
    similarity_threshold: float = 0.7,
    min_chunk_size: int = 100,
    max_chunk_size: int = 600,
) -> list[Chunk]:
    """
    Semantic chunking: splits text where adjacent sentences have low cosine
    similarity. Falls back to fixed-size if no embedding model is available.
    """
    chunks: list[Chunk] = []
    chunk_id = 0

    sections = document.sections if document.sections else [{"heading": "", "level": 0, "content": document.raw_text}]

    for section in sections:
        content = section.get("content", "") or section.get("heading", "")
        if not content.strip():
            continue

        sentences = _split_sentences(content)
        if len(sentences) <= 1:
            section_chunks = [content]
        else:
            section_chunks = _semantic_merge(
                sentences,
                threshold=similarity_threshold,
                min_size=min_chunk_size,
                max_size=max_chunk_size,
            )

        for i, chunk_text in enumerate(section_chunks):
            chunks.append(Chunk(
                id=chunk_id,
                text=chunk_text,
                char_count=len(chunk_text),
                strategy="semantic",
                source_file=document.filename,
                section_heading=section.get("heading", ""),
                heading_level=section.get("level", 0),
                chunk_index=i,
            ))
            chunk_id += 1

    return chunks


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences on Chinese and English punctuation."""
    raw = re.split(r"(?<=[。！？\.\!\?\n])\s*", text)
    return [s.strip() for s in raw if s.strip()]


_SEMANTIC_MODEL: object | None = None
_SEMANTIC_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # English mainline; zh-era model removed


def _semantic_embedder():
    """Load the sentence embedder once (module-level cache), offline-first.

    Tries the local English model only; never dials out. Returns None when it
    is unavailable so _semantic_merge can fall back to length-based merging.

    Note: HF_HUB_OFFLINE=1 is required, not just local_files_only=True —
    sentence-transformers still HEADs huggingface.co for adapter_config.json
    on a model id, and on an offline host each attempt stalls ~1min (observed
    ~305s across retries). The offline flag short-circuits the network layer.
    """
    global _SEMANTIC_MODEL
    if _SEMANTIC_MODEL is None:
        try:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from sentence_transformers import SentenceTransformer
            _SEMANTIC_MODEL = SentenceTransformer(_SEMANTIC_MODEL_NAME, local_files_only=True)
        except Exception:
            _SEMANTIC_MODEL = False  # unavailable: use length-based fallback
    return _SEMANTIC_MODEL or None


def _semantic_merge(
    sentences: list[str],
    threshold: float,
    min_size: int,
    max_size: int,
) -> list[str]:
    """
    Merge sentences into chunks. Tries to use embedding similarity; falls back
    to length-based merging if no embedding model is loaded.
    """
    try:
        model = _semantic_embedder()
        embeddings = model.encode(sentences, normalize_embeddings=True)
        use_similarity = True
    except Exception:
        use_similarity = False

    if not use_similarity:
        return _length_based_merge(sentences, min_size, max_size)

    chunks = []
    current = [sentences[0]]
    current_emb = [embeddings[0]]

    for i in range(1, len(sentences)):
        # Cosine similarity with the mean of current chunk
        chunk_mean = sum(current_emb) / len(current_emb)
        chunk_mean = chunk_mean / (sum(chunk_mean ** 2) ** 0.5 + 1e-8)

        sim = float(sum(a * b for a, b in zip(embeddings[i], chunk_mean)))

        proposed_len = sum(len(s) for s in current) + len(sentences[i])

        if sim >= threshold and proposed_len <= max_size:
            current.append(sentences[i])
            current_emb.append(embeddings[i])
        else:
            chunks.append(" ".join(current))
            current = [sentences[i]]
            current_emb = [embeddings[i]]

    if current:
        chunks.append(" ".join(current))

    return chunks


def _length_based_merge(
    sentences: list[str],
    min_size: int,
    max_size: int,
) -> list[str]:
    """Fallback: merge sentences until reaching min_size, split before exceeding max_size."""
    chunks = []
    current = []
    current_len = 0

    for sent in sentences:
        sl = len(sent)
        if current_len + sl > max_size and current_len >= min_size:
            chunks.append(" ".join(current))
            current = [sent]
            current_len = sl
        else:
            current.append(sent)
            current_len += sl

    if current:
        chunks.append(" ".join(current))
    return chunks


# ============================================================================
# Strategy: Hierarchical Chunking
# ============================================================================

def chunk_hierarchical(
    document: Document,
    heading_levels: tuple[int, ...] = (1, 2, 3),
    min_chunk_size: int = 150,
) -> list[Chunk]:
    """
    Hierarchical chunking: splits document by section headings, respecting
    the document's natural structure. Small sections may be merged.
    """
    chunks: list[Chunk] = []
    chunk_id = 0

    if not document.sections:
        # No headings detected, fall back to fixed
        return chunk_fixed(document)

    for section in document.sections:
        content = section.get("content", "") or section.get("heading", "")
        heading = section.get("heading", "")
        level = section.get("level", 0)

        if level in heading_levels and len(content) > min_chunk_size * 2:
            # Split large sections into sub-chunks
            sub_texts = _fixed_window(content, chunk_size=500, chunk_overlap=50)
        else:
            sub_texts = [content] if content.strip() else []

        for i, sub in enumerate(sub_texts):
            chunks.append(Chunk(
                id=chunk_id,
                text=sub,
                char_count=len(sub),
                strategy="hierarchical",
                source_file=document.filename,
                section_heading=heading,
                heading_level=level,
                chunk_index=i,
            ))
            chunk_id += 1

    # Merge very small adjacent chunks into their neighbors
    chunks = _merge_small_chunks(chunks, min_chunk_size)
    return chunks


def _merge_small_chunks(chunks: list[Chunk], min_size: int) -> list[Chunk]:
    """Merge chunks below min_size into adjacent chunks (same section)."""
    if len(chunks) <= 1:
        return chunks

    merged = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.char_count < min_size:
            # Try to prepend to next chunk (same section)
            if (i + 1 < len(chunks)
                    and chunks[i + 1].section_heading == chunk.section_heading):
                next_c = chunks[i + 1]
                combined = chunk.text + "\n" + next_c.text
                chunks[i + 1] = Chunk(
                    id=next_c.id, text=combined, char_count=len(combined),
                    strategy=next_c.strategy, source_file=next_c.source_file,
                    section_heading=next_c.section_heading,
                    heading_level=next_c.heading_level,
                    chunk_index=next_c.chunk_index,
                )
                i += 1  # skip merged chunk
            elif merged:
                # Append to previous chunk
                prev = merged[-1]
                combined = prev.text + "\n" + chunk.text
                merged[-1] = Chunk(
                    id=prev.id, text=combined, char_count=len(combined),
                    strategy=prev.strategy, source_file=prev.source_file,
                    section_heading=prev.section_heading,
                    heading_level=prev.heading_level,
                    chunk_index=prev.chunk_index,
                )
            else:
                merged.append(chunk)
        else:
            merged.append(chunk)
        i += 1

    return merged


# ============================================================================
# Chunk I/O
# ============================================================================

def save_chunks(chunks: list[Chunk], filepath: str | Path):
    """Save chunks to JSON."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in chunks], f, ensure_ascii=False, indent=2)


def load_chunks(filepath: str | Path) -> list[Chunk]:
    """Load chunks from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        Chunk(
            id=d["id"], text=d["text"], char_count=d["char_count"],
            strategy=d["strategy"], source_file=d.get("source_file", ""),
            section_heading=d.get("section_heading", ""),
            heading_level=d.get("heading_level", 0),
            chunk_index=d.get("chunk_index", 0),
        )
        for d in data
    ]
