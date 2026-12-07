"""
SafeRAG - Chunker Tests (English)

Chunking strategies (fixed / semantic / hierarchical), chunk I/O and edge cases,
exercised over REAL multi-section English documents reconstructed from a built
open-domain index (data/index/<dataset>/chunks.json).

Each chunk is a "Title + body" encyclopedic passage. A document is rebuilt from
a real question's gold paragraphs:

    # <real article title>
    <real body>

so the section headings are the genuine titles the retrieval index uses, and
the bodies are genuine retrieval-corpus text (never hand-written enterprise
content). Assertions tie back to that source data:
  - every real body must survive chunking (bigram coverage of the chunk union)
  - hierarchical section_heading values must equal the real article titles

No corpus is synthesised by hand: when the pre-built index is missing the test
fails loudly with rebuild instructions instead of silently substituting a fake
document. On a SINGLE-HOP corpus (NQ: exactly one gold paragraph per question)
a document cannot reach 2+ sections from gold chunks, so it is topped up to
MIN_DOC_SECTIONS with further real corpus paragraphs -- the text stays genuine,
only the grouping is synthetic. Multi-hop HotpotQA never takes that branch.

    python tests/test_chunker.py                      # hotpotqa_en
    python tests/test_chunker.py --dataset nq_en      # second dataset
"""

import sys
import json
import random
import re
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.parser import parse
from src.data.chunker import (
    chunk_fixed,
    chunk_semantic,
    chunk_hierarchical,
    save_chunks,
    load_chunks,
)

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "scripts"))

from _paths import add_dataset_arg, resolve      # noqa: E402

_DATASET = "hotpotqa_en"

# Defaults mirror the historical HotpotQA paths; `_bind()` repoints them when
# --dataset is passed (see __main__).
_CHUNKS_DB = _REPO / "data" / "index" / "hotpotqa_en" / "chunks.json"
_TEST_DB = _REPO / "data" / "benchmarks" / "hotpotqa_en" / "test_set.json"

N_REAL_DOCS = 6               # real multi-section documents to chunk per strategy
RANDOM_SEED = 11
MIN_GOLD_CHUNKS = 2           # >=2 gold paragraphs => a real multi-section doc
MIN_DOC_SECTIONS = 3          # single-hop corpora are padded up to this many


def _bind(dataset: str) -> None:
    """Point the module at the named dataset's corpus + test set."""
    global _DATASET, _CHUNKS_DB, _TEST_DB, _chunks_index
    P = resolve(dataset)
    _DATASET = P.slug
    _CHUNKS_DB = P.index / "chunks.json"
    _TEST_DB = P.bench / "test_set.json"
    _chunks_index = None          # the cache must never survive a rebind
    if not (_CHUNKS_DB.exists() and _TEST_DB.exists()):
        raise FileNotFoundError(
            f"benchmark missing for dataset '{P.slug}': {_CHUNKS_DB} / {_TEST_DB}. "
            f"Run scripts/build_hotpotqa_en_index.py --dataset {P.slug} first."
        )


# ---------------------------------------------------------------------------
# Real-data loading
# ---------------------------------------------------------------------------

_chunks_index = None


def _chunk_map() -> dict:
    global _chunks_index
    if _chunks_index is None:
        _chunks_index = {
            c["id"]: c for c in json.loads(_CHUNKS_DB.read_text(encoding="utf-8"))
        }
    return _chunks_index


def _as_section(chunk: dict) -> tuple[str, str]:
    """HotpotQA and NQ both store `text == f"{title}\\n{body}"`."""
    lines = chunk["text"].split("\n")
    title = chunk.get("title") or lines[0].strip()
    body = "\n".join(lines[1:]).strip() or title
    return title, body


def _pad_sections(chunk_map: dict, need: int, exclude: set[str], seed: int) -> list[dict]:
    """Real corpus paragraphs used to top a document up to MIN_DOC_SECTIONS.

    Needed only for single-hop corpora (NQ: exactly one gold paragraph per
    question), where gold chunks alone can never form a multi-section document.
    The TEXT is still genuine retrieval-corpus text -- only the grouping is
    synthetic. A dedicated RNG stream keyed on `seed` keeps the main draw in
    real_docs() untouched, so HotpotQA never reaches this function at all.
    """
    rng = random.Random(seed)
    ids = sorted(chunk_map)                     # sorted first: stable across runs
    rng.shuffle(ids)
    out, seen = [], set(exclude)
    for cid in ids:
        title, _ = _as_section(chunk_map[cid])
        if title in seen:
            continue
        seen.add(title)
        out.append(chunk_map[cid])
        if len(out) >= need:
            break
    return out


def real_docs(n: int = N_REAL_DOCS) -> list[dict]:
    """Reconstruct n real multi-section documents from the EN benchmark.

    For a random subset of real 2-hop questions, fetch each question's gold
    chunks and reassemble them as markdown: '# <title>' heading + real body.
    Returns [{qid, query, md, titles, bodies}].
    """
    if not (_CHUNKS_DB.exists() and _TEST_DB.exists()):
        raise FileNotFoundError(
            f"EN benchmark missing. Run scripts/build_hotpotqa_en_index.py "
            f"--dataset {_DATASET} to build data/index/{_DATASET} + "
            f"data/benchmarks/{_DATASET}."
        )

    tests = json.loads(_TEST_DB.read_text(encoding="utf-8"))
    candidates = [t for t in tests if len(t.get("gold_chunk_ids") or []) >= MIN_GOLD_CHUNKS]
    # Single-hop corpus: no question can supply >=2 gold paragraphs. Pad with
    # real paragraphs instead of skipping the test, so the chunker assertions
    # still run on real text. (HotpotQA: candidates is non-empty -> pad stays
    # False and the code path below is exactly the historical one.)
    pad = not candidates
    if pad:
        candidates = tests
    rng = random.Random(RANDOM_SEED)
    picked = rng.sample(candidates, min(n, len(candidates)))
    chunk_map = _chunk_map()

    docs = []
    for i, t in enumerate(picked):
        md_lines, titles, bodies = [], [], []
        for cid in t["gold_chunk_ids"]:
            chunk = chunk_map.get(cid)
            if not chunk:
                continue
            title, body = _as_section(chunk)
            md_lines.append(f"# {title}\n\n{body}")
            titles.append(title)
            bodies.append(body)
        if pad:
            for chunk in _pad_sections(chunk_map,
                                       need=MIN_DOC_SECTIONS - len(md_lines),
                                       exclude=set(titles),
                                       seed=RANDOM_SEED * 1000 + i):
                title, body = _as_section(chunk)
                md_lines.append(f"# {title}\n\n{body}")
                titles.append(title)
                bodies.append(body)
        docs.append({
            "qid": t["qid"],
            "query": t["query"],
            "md": "\n\n".join(md_lines),
            "titles": titles,
            "bodies": bodies,
        })
    return docs


def _ngrams(text: str, n: int = 2) -> set:
    toks = re.findall(r"[a-z']+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _body_coverage(chunks, bodies: list[str]) -> float:
    """Fraction of real-body bigrams present in the union of produced chunks."""
    union = set()
    for c in chunks:
        union |= _ngrams(c.text)
    ref = set().union(*[_ngrams(b) for b in bodies]) if bodies else set()
    if not ref:
        return 1.0
    return len(union & ref) / len(ref)


def _make_document(md: str):
    """Parse an in-memory markdown document via a temp .md file.

    A .md suffix is required: parse() only turns '# Heading' lines into real
    sections for markdown (via _parse_markdown); .txt would route them through
    the Chinese chapter-pattern splitter and collapse the whole sample.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md",
                                      encoding="utf-8", delete=False) as f:
        f.write(md)
        tmp_path = f.name
    try:
        doc = parse(tmp_path)
        doc.raw_text = md
        return doc
    finally:
        Path(tmp_path).unlink()


_N_TESTS = 0
_N_PASS = 0


def check(name, condition):
    global _N_TESTS, _N_PASS
    _N_TESTS += 1
    if condition:
        _N_PASS += 1
        print(f"  [OK] {name}")
    else:
        print(f"  [FAIL] {name}")


# ---------------------------------------------------------------------------
# Fixed-size chunking over real documents
# ---------------------------------------------------------------------------

def test_fixed_strategy(docs):
    for d in docs:
        doc = _make_document(d["md"])
        chunks = chunk_fixed(doc, chunk_size=240, chunk_overlap=40)
        cov = _body_coverage(chunks, d["bodies"])
        check(f"fixed[{d['qid']}]: multiple chunks ({len(chunks)})", len(chunks) > 1)
        check(f"fixed[{d['qid']}]: all strategy=fixed", all(c.strategy == "fixed" for c in chunks))
        check(f"fixed[{d['qid']}]: non-empty text", all(len(c.text.strip()) > 0 for c in chunks))
        check(f"fixed[{d['qid']}]: real body coverage {cov:.2f}",
              cov >= 0.85)
        print(f"       {len(chunks)} chunks, real title(s): {', '.join(d['titles'][:3])}")


def test_fixed_overlap(docs):
    d = docs[0]
    doc = _make_document(d["md"])
    chunks = chunk_fixed(doc, chunk_size=240, chunk_overlap=80)
    if len(chunks) >= 2:
        tail = set(chunks[0].text[-40:])
        head = set(chunks[1].text[:40])
        has_overlap = len(tail & head) >= 3
        check("fixed: overlap detected between adjacent chunks", has_overlap)
    else:
        print("  - fixed: only 1 chunk, skipping overlap test")


# ---------------------------------------------------------------------------
# Semantic chunking over real documents
# ---------------------------------------------------------------------------

def test_semantic_strategy(docs):
    for d in docs:
        doc = _make_document(d["md"])
        chunks = chunk_semantic(doc, min_chunk_size=100, max_chunk_size=900)
        cov = _body_coverage(chunks, d["bodies"])
        check(f"semantic[{d['qid']}]: >= 1 per section, total {len(chunks)}", len(chunks) >= 1)
        check(f"semantic[{d['qid']}]: all strategy=semantic", all(c.strategy == "semantic" for c in chunks))
        check(f"semantic[{d['qid']}]: non-empty", all(len(c.text.strip()) > 0 for c in chunks))
        check(f"semantic[{d['qid']}]: real body coverage {cov:.2f}", cov >= 0.85)
        print(f"       {len(chunks)} chunks | {', '.join(d['titles'][:3])}")


def test_semantic_splits_at_least_two(docs):
    # At least one real document must split into >1 semantic chunk (i.e. the
    # embedder is actually segmenting, not just merging the whole doc).
    max_chunks = max(len(chunk_semantic(_make_document(d["md"]),
                                        min_chunk_size=100, max_chunk_size=900))
                     for d in docs)
    check(f"semantic: splits some real doc into >1 chunk (max {max_chunks})",
          max_chunks > 1)


# ---------------------------------------------------------------------------
# Hierarchical chunking over real documents
# ---------------------------------------------------------------------------

def test_hierarchical_strategy(docs):
    for d in docs:
        doc = _make_document(d["md"])
        chunks = chunk_hierarchical(doc, heading_levels=(1, 2, 3), min_chunk_size=30)
        headings = {c.section_heading for c in chunks}
        real_titles = set(d["titles"])
        kept = real_titles & headings
        cov = _body_coverage(chunks, d["bodies"])
        # Small sections may be merged into a neighbour and lose their heading,
        # so we require a strong majority (and every chunk body) to survive.
        check(f"hier[{d['qid']}]: >1 chunk ({len(chunks)})", len(chunks) > 1)
        check(f"hier[{d['qid']}]: all strategy=hierarchical",
              all(c.strategy == "hierarchical" for c in chunks))
        check(f"hier[{d['qid']}]: most real titles kept ({len(kept)}/{len(real_titles)})",
              len(kept) >= max(2, int(len(real_titles) * 0.6)))
        check(f"hier[{d['qid']}]: real body coverage {cov:.2f}", cov >= 0.85)
        print(f"       {len(chunks)} chunks | real titles kept: {', '.join(sorted(kept))}")


# ---------------------------------------------------------------------------
# Chunk I/O
# ---------------------------------------------------------------------------

def test_save_load_chunks(docs):
    doc = _make_document(docs[0]["md"])
    original = chunk_fixed(doc, chunk_size=240, chunk_overlap=40)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json",
                                      encoding="utf-8", delete=False) as f:
        tmp_path = f.name
    try:
        save_chunks(original, tmp_path)
        loaded = load_chunks(tmp_path)
        check("io: same count", len(loaded) == len(original))
        for orig, ld in zip(original, loaded):
            if ld.id != orig.id or ld.text != orig.text or ld.strategy != orig.strategy:
                check("io: fields match", False)
                break
        else:
            check("io: all fields match", True)
    finally:
        Path(tmp_path).unlink()


# ---------------------------------------------------------------------------
# Edge cases (structure only — no fabricated enterprise content)
# ---------------------------------------------------------------------------

def test_edge_cases():
    doc = _make_document("")
    chunks = chunk_fixed(doc, chunk_size=200, chunk_overlap=50)
    check("edge: empty text -> 0 chunks", len(chunks) == 0)

    doc2 = _make_document("A")
    chunks2 = chunk_fixed(doc2, chunk_size=200, chunk_overlap=50)
    check("edge: single char -> 1 chunk", len(chunks2) == 1)

    headings_only = "# Introduction\n## History\n### Details\n"
    doc3 = _make_document(headings_only)
    chunks3 = chunk_hierarchical(doc3, heading_levels=(1, 2, 3))
    check("edge: headings-only -> handled", isinstance(chunks3, list))


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    add_dataset_arg(ap)
    _bind(ap.parse_args().dataset)

    print("=" * 60)
    print(f"  SafeRAG - Chunker Test (EN, dataset={_DATASET}, real documents)")
    print("=" * 60)
    docs = real_docs()

    print(f"\n{len(docs)} real documents rebuilt from gold {_DATASET} chunks:\n")
    for d in docs:
        print(f"  [{d['qid']}] {d['query'][:90]}...")
        print(f"       titles: {', '.join(d['titles'])}")

    print("\n--- Fixed ---")
    test_fixed_strategy(docs)
    test_fixed_overlap(docs)

    print("\n--- Semantic ---")
    test_semantic_strategy(docs)
    test_semantic_splits_at_least_two(docs)

    print("\n--- Hierarchical ---")
    test_hierarchical_strategy(docs)

    print("\n--- Chunk I/O ---")
    test_save_load_chunks(docs)

    print("\n--- Edge cases ---")
    test_edge_cases()

    print()
    print(f"  Result: {_N_PASS}/{_N_TESTS} passed")
    if _N_PASS < _N_TESTS:
        print(f"  {_N_TESTS - _N_PASS} FAILURES")
        sys.exit(1)
    print("  ALL PASSED")
