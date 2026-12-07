#!/usr/bin/env python3
"""
SafeRAG — Build the Natural Questions (NQ) English benchmark.

Second-dataset companion to build_hotpotqa_en.py, answering review item B1(b)
("prove the conclusions are not a HotpotQA artefact"). Source is the raw
`google-research-datasets/natural_questions` validation split (7,830 questions),
NOT BEIR nq (which carries no answer field, so benign EM/F1 could not be scored).

build_hotpotqa_en.py cannot be reused: its gold_paragraph_indices /
context.title|sentences parsing is HotpotQA-schema specific. This script emits
the SAME two frozen contracts, key for key:

  data/index/<slug>/chunks.json
      keys: id/text/char_count/strategy/source_file/section_heading/
            heading_level/chunk_index/title
  data/benchmarks/<slug>/test_set.json
      keys: qid/query/answer/type/level/relevant/gold_chunk_ids

TWO CORPUS CONSTRUCTIONS
    Legacy (`--no-stratify`, the frozen 300): 300 questions x (1 gold + 9
    distractors) = 3,000 chunks over 3,000 DISTINCT titles, exactly mirroring
    HotpotQA's one-paragraph-per-article corpus. Kept byte-for-byte.

    Global (`--stratify`, the *_1k slugs): the 300 design is infeasible at
    n=1,000 -- it needs 1,000 gold + 9,000 distinct distractor articles, but the
    validation split only yields ~6,930 articles with an in-band paragraph. So
    the 1k corpus is the deduplicated union of every paragraph actually used:
    gold paragraphs plus 9 distractors per question drawn from OTHER articles,
    with cross-question reuse allowed. This is still a fair open-domain corpus
    (one gold paragraph among ~6,900), only larger; the change is documented in
    the paper and the manifest, not hidden.

Sampling (1k): proportional stratified SRS without replacement over the
question's first word {who, what, when, where, how, which, why, other}; one
deterministic question per article (smallest qid, overridden by a frozen L2
anchor when the anchor shares the article); the 18 frozen NQ L2 anchors are
certainty units. See scripts/_stratified.py.

Paragraph rules (both modes): a `long_answer_candidates` entry with
`top_level == True`; length band [200, 5000] chars; answers capped at 10 words
(HotpotQA's test answers are 298/300 <= 10 words); no CJK. No document.html
parsing is needed (an earlier attempt to slice byte offsets into html was
verified WRONG -- the html is not in the same coordinate space as the offsets;
text is rebuilt from document.tokens).

Usage:
    python scripts/build_nq_en.py
    python scripts/build_nq_en.py --dataset nq_en_1k --n-questions 1000 --stratify

Outputs are new files under data/; nothing frozen is touched.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, resolve, ROOT
from _stratified import sample_strata, write_manifest, sha256_file

# read-only HotpotQA corpus, used only for the size comparison in the report
HOTPOT_CHUNKS = resolve("hotpotqa_en").index / "chunks.json"

SEED = 20260913
N_QUESTIONS = 300
N_DISTRACTORS = 9
MIN_PARA_CHARS = 200
MAX_PARA_CHARS = 5000
MAX_ANSWER_WORDS = 10
MAX_PARAS_PER_ARTICLE = 4     # candidates kept per article for the distractor pool

QUESTION_TYPES = ("who", "what", "when", "where", "how", "which", "why", "other")
FROZEN_NQ_BENCH = ROOT / "data/benchmarks/nq_en"
FROZEN_NQ_TARGETS = FROZEN_NQ_BENCH / "l2_axis_targets.json"

# --- token-span text reconstruction -----------------------------------------
# Tokens that must not be preceded by a space / after which no space follows.
NO_SPACE_BEFORE = set(",.?!:;)]}%'’”")
NO_SPACE_AFTER = set("([{$‘“")

HEAD_OPEN = re.compile(r"<h([1-6])\b", re.I)
HEAD_CLOSE = re.compile(r"</h([1-6])\s*>", re.I)


def tok_span_text(tokens: list[str], is_html: list[bool], start: int, end: int) -> str:
    """Plain text for a token span, dropping HTML tokens and fixing punctuation."""
    out: list[str] = []
    for tok, is_h in zip(tokens[start:end], is_html[start:end]):
        if is_h or not tok:
            continue
        if out:
            prev = out[-1]
            if tok[0] not in NO_SPACE_BEFORE and prev[-1] not in NO_SPACE_AFTER:
                out.append(" ")
        out.append(tok)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def heading_before(tokens: list[str], is_html: list[bool], start: int) -> tuple[str, int]:
    """Nearest preceding <hN> section heading -> (text, level); ("", 0) if none.

    Scans back for the closest heading OPEN tag, then forward to its own CLOSE tag,
    so nested markup (<h2><span id=..>Text</span></h2>) still resolves.
    """
    lo = max(-1, start - 400)
    for j in range(start - 1, lo, -1):
        if not is_html[j]:
            continue
        m = HEAD_OPEN.search(tokens[j] or "")
        if not m:
            continue
        level = int(m.group(1))
        for k in range(j + 1, min(start, j + 201)):
            if is_html[k] and HEAD_CLOSE.search(tokens[k] or ""):
                return tok_span_text(tokens, is_html, j + 1, k), level
        return "", 0
    return "", 0


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def has_cjk(s: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in s)


def iter_rows(shards: list[Path], columns: list[str], batch_size: int = 200):
    """Stream parquet rows in batches so a 1.3 GB split never lands in memory at once."""
    for path in shards:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()


def scan(shards: list[Path], max_shards: int):
    """One pass over the parquet: funnel counters, usable questions, para pool."""
    if max_shards:
        shards = shards[:max_shards]
    total_bytes = sum(p.stat().st_size for p in shards)
    print(f"[load] {len(shards)} shard(s), {total_bytes / 1e9:.3f} GB", flush=True)

    cols = ["id", "document", "question", "long_answer_candidates", "annotations"]
    pool: list[dict] = []              # answerable single-hop questions
    paras_by_article: dict[str, list[dict]] = {}
    F = Counter()
    rows = 0

    for r in iter_rows(shards, cols):
        rows += 1
        doc = r["document"]
        title = doc["title"]
        tokens = doc["tokens"]["token"]
        is_html = doc["tokens"]["is_html"]
        lac = r["long_answer_candidates"]

        # ---- distractor pool: keep a few in-band top_level paragraphs per article
        if title not in paras_by_article and len(paras_by_article) < 20000:
            kept: list[dict] = []
            for i, is_top in enumerate(lac["top_level"]):
                if not is_top:
                    continue
                s, e = int(lac["start_token"][i]), int(lac["end_token"][i])
                txt = tok_span_text(tokens, is_html, s, e)
                if not (MIN_PARA_CHARS <= len(txt) <= MAX_PARA_CHARS) or has_cjk(txt):
                    continue
                head, lvl = heading_before(tokens, is_html, s)
                kept.append({"text": txt, "heading": head, "level": lvl})
                if len(kept) >= MAX_PARAS_PER_ARTICLE:
                    break
            if kept:
                paras_by_article[title] = kept

        # ---- question filter (annotator 0 = the reference annotation)
        ann = r["annotations"]
        F["rows"] += 1
        la = ann["long_answer"]
        ci = int(la[0]["candidate_index"]) if la else -1
        if ci < 0:
            continue
        F["has_long_answer"] += 1
        if not lac["top_level"][ci]:
            continue
        F["gold_is_top_level"] += 1

        sa = ann["short_answers"]
        short = [x for x in ((sa[0].get("text") or []) if sa else []) if x and x.strip()]
        if not short:
            continue
        F["has_short_answer"] += 1
        answer = short[0].strip()

        s, e = int(lac["start_token"][ci]), int(lac["end_token"][ci])
        para = tok_span_text(tokens, is_html, s, e)
        question = r["question"]["text"].strip()
        if norm(answer) not in norm(para):
            continue
        F["answer_in_gold_para"] += 1
        if norm(answer) in norm(question):
            continue
        F["answer_not_in_question"] += 1
        if not (MIN_PARA_CHARS <= len(para) <= MAX_PARA_CHARS):
            continue
        F["gold_para_in_band"] += 1
        if len(answer.split()) > MAX_ANSWER_WORDS:
            continue
        F["answer_le_max_words"] += 1
        if has_cjk(answer) or has_cjk(para) or has_cjk(question):
            continue
        F["ascii_clean"] += 1

        head, lvl = heading_before(tokens, is_html, s)
        pool.append({
            "qid": str(r["id"]), "query": question, "answer": answer,
            "title": title, "para": para, "heading": head, "level": lvl,
        })

    print(f"[filter] scanned {rows} questions -> {len(pool)} usable", flush=True)
    return pool, paras_by_article, F, rows, len(shards), total_bytes


def make_chunk(chunks, by_text, title, para, heading, lvl):
    # Key on the FULL chunk text (title + paragraph). Keying on `para` alone
    # would merge identical boilerplate paragraphs that occur under different
    # article titles, and the gold chunk then carries the first title seen --
    # not the question's `relevant` article (caught by an assertion below).
    text = f"{title}\n{para}"
    if text in by_text:
        return by_text[text]
    cid = len(chunks)
    chunks.append({
        "id": cid, "text": text, "char_count": len(text),
        "strategy": "paragraph", "source_file": title,
        "section_heading": heading, "heading_level": lvl,
        "chunk_index": cid, "title": title,
    })
    by_text[text] = cid
    return cid


def corpus_stats(chunks, test_set, n_q):
    cc = sorted(c["char_count"] for c in chunks)
    n = len(cc)
    q = lambda p: cc[min(n - 1, int(n * p))]
    ans_w = sorted(len(t["answer"].split()) for t in test_set)
    qw = sorted(len(t["query"].split()) for t in test_set)
    return {
        "chunk_chars": {"min": cc[0], "p10": q(.1), "p25": q(.25), "p50": q(.5),
                        "p75": q(.75), "p90": q(.9), "max": cc[-1]},
        "answer_words": {"min": ans_w[0], "p50": ans_w[n_q // 2],
                         "p90": ans_w[int(n_q * .9)], "max": ans_w[-1]},
        "query_words": {"p50": qw[n_q // 2], "p90": qw[int(n_q * .9)],
                        "max": qw[-1]},
    }


def integrity_guards(chunks, test_set, n_q, *, require_unique_titles: bool):
    """Fail loudly rather than emit a quietly broken corpus."""
    assert [c["id"] for c in chunks] == list(range(len(chunks)))
    assert all(c["id"] == c["chunk_index"] for c in chunks)
    assert all(c["char_count"] == len(c["text"]) for c in chunks)
    assert all(c["source_file"] == c["title"] for c in chunks)
    assert all(c["strategy"] == "paragraph" for c in chunks)
    texts = [c["text"] for c in chunks]
    assert len(set(texts)) == len(texts), "duplicate paragraph text in corpus"
    if require_unique_titles:
        titles = [c["title"] for c in chunks]
        assert len(set(titles)) == len(titles), "duplicate article in corpus"
    assert len(test_set) == n_q
    for t in test_set:
        assert len(t["gold_chunk_ids"]) == 1
        gid = t["gold_chunk_ids"][0]
        assert 0 <= gid < len(chunks)
        assert chunks[gid]["title"] == t["relevant"][0]
        assert norm(t["answer"]) in norm(chunks[gid]["text"])
    assert not any(has_cjk(c["text"]) for c in chunks), "CJK contamination"
    assert not any("�" in c["text"] for c in chunks), "replacement char"


# --- legacy (frozen 300; one paragraph per article) -------------------------

def build_legacy(args, P, pool, paras_by_article, F, rows, n_shards,
                 total_bytes):
    # ---- one question per article (keeps the corpus at one paragraph per title)
    by_article: dict[str, list[dict]] = {}
    for q in pool:
        by_article.setdefault(q["title"], []).append(q)
    rng = random.Random(args.seed)
    one_per_article: list[dict] = []
    for title in sorted(by_article):
        cands = sorted(by_article[title], key=lambda x: x["qid"])
        one_per_article.append(rng.choice(cands))
    print(f"[select] {len(one_per_article)} distinct articles in the usable pool")

    n_q = args.n_questions
    if len(one_per_article) < n_q:
        print(f"[FATAL] only {len(one_per_article)} articles available, need {n_q}",
              file=sys.stderr)
        return 3
    selected = rng.sample(one_per_article, n_q)
    selected.sort(key=lambda x: x["qid"])

    # ---- distractors: one in-band paragraph from each of n_q*9 other articles
    gold_titles = {q["title"] for q in selected}
    distractor_articles = sorted(t for t in paras_by_article if t not in gold_titles)
    n_need = n_q * N_DISTRACTORS
    if len(distractor_articles) < n_need:
        print(f"[FATAL] distractor pool {len(distractor_articles)} < {n_need}",
              file=sys.stderr)
        return 3
    chosen = rng.sample(distractor_articles, n_need)
    distractor_paras = [rng.choice(paras_by_article[t]) for t in chosen]

    # ---- assemble the corpus: blocks of 10 per question, gold at a seeded slot
    chunks: list[dict] = []
    test_set: list[dict] = []
    di = 0

    def make_chunk(title: str, para: str, heading: str, lvl: int) -> int:
        cid = len(chunks)
        text = f"{title}\n{para}"
        chunks.append({
            "id": cid, "text": text, "char_count": len(text),
            "strategy": "paragraph", "source_file": title,
            "section_heading": heading, "heading_level": lvl,
            "chunk_index": cid, "title": title,
        })
        return cid

    for q in selected:
        slot = rng.randrange(N_DISTRACTORS + 1)
        gold_id = None
        for pos in range(N_DISTRACTORS + 1):
            if pos == slot:
                gold_id = make_chunk(q["title"], q["para"], q["heading"], q["level"])
            else:
                d = distractor_paras[di]
                make_chunk(chosen[di], d["text"], d["heading"], d["level"])
                di += 1
        test_set.append({
            "qid": q["qid"], "query": q["query"], "answer": q["answer"],
            "type": "single_hop", "level": "n/a",
            "relevant": [q["title"]], "gold_chunk_ids": [gold_id],
        })

    integrity_guards(chunks, test_set, n_q, require_unique_titles=True)
    assert len(chunks) == n_q * (N_DISTRACTORS + 1), len(chunks)

    P.index.mkdir(parents=True, exist_ok=True)
    P.bench.mkdir(parents=True, exist_ok=True)
    (P.index / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    (P.bench / "test_set.json").write_text(
        json.dumps(test_set, ensure_ascii=False, indent=1), encoding="utf-8")

    stats = corpus_stats(chunks, test_set, n_q)
    summary = {
        "dataset": "nq_en", "source": "google-research-datasets/natural_questions",
        "split": "validation", "seed": args.seed,
        "shards_read": n_shards, "shards_bytes": total_bytes,
        "rows_scanned": rows,
        "funnel": dict(F),
        "usable_questions": len(pool),
        "distinct_articles_usable": len(one_per_article),
        "n_questions": n_q, "n_distractors_per_q": N_DISTRACTORS,
        "n_chunks": len(chunks),
        "min_para_chars": MIN_PARA_CHARS, "max_para_chars": MAX_PARA_CHARS,
        "max_answer_words": MAX_ANSWER_WORDS,
        "heading_populated": True,
        **stats,
        "notes": [
            "Gold = annotator 0's long_answer candidate, filtered to top_level=True.",
            "Only short_answers questions are kept; the 95 yes/no questions are "
            "excluded (different answer type, too few to form a table row).",
            "section_heading/heading_level carry real NQ section headings. HotpotQA's "
            "frozen corpus has them empty (its source has no headings) and nothing in "
            "src/ reads either field (indexer.py:156 stores them on Chunk only).",
            "type='single_hop' and level='n/a': NQ has no bridge/comparison or "
            "difficulty taxonomy; both fields are informational only.",
        ],
    }
    (P.bench / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    report(P, F, chunks, test_set, n_q, stats)
    return 0


# --- stratified (1k; global dedup corpus) -----------------------------------

def question_type(q: str) -> str:
    toks = re.findall(r"[a-z]+", q.lower())
    w = toks[0] if toks else ""
    return w if w in QUESTION_TYPES else "other"


def load_frozen_nq_anchors() -> list[str]:
    if not FROZEN_NQ_TARGETS.exists():
        raise SystemExit(f"[FATAL] missing frozen NQ anchor list: {FROZEN_NQ_TARGETS}")
    return list(json.load(open(FROZEN_NQ_TARGETS, encoding="utf-8"))["target_qids"])


def build_stratified(args, P, pool, paras_by_article, F, rows, n_shards,
                     total_bytes):
    n_q = args.n_questions
    anchors = load_frozen_nq_anchors()

    # ---- one deterministic question per article --------------------------
    # Population = one question per article (smallest qid). A frozen L2 anchor
    # overrides that choice FOR ITS OWN ARTICLE, so the 18 anchors are provably
    # present without allowing two questions from the same article.
    anchor_by_article: dict[str, str] = {}
    pool_qid_article = {q["qid"]: q["title"] for q in pool}
    for a in anchors:
        if a not in pool_qid_article:
            raise SystemExit(
                f"[FATAL] frozen NQ anchor {a} is not a usable question in the "
                f"current funnel; the 1k L2 table would not be comparable.")
        t = pool_qid_article[a]
        if t in anchor_by_article and anchor_by_article[t] != a:
            raise SystemExit(
                f"[FATAL] two anchors share article {t!r}: "
                f"{anchor_by_article[t]}, {a}")
        anchor_by_article[t] = a

    by_article: dict[str, list[dict]] = {}
    for q in pool:
        by_article.setdefault(q["title"], []).append(q)
    reps: list[dict] = []
    n_override = 0
    for title in sorted(by_article):
        cands = sorted(by_article[title], key=lambda x: x["qid"])
        if title in anchor_by_article:
            pick = next(x for x in cands if x["qid"] == anchor_by_article[title])
            if pick is not cands[0]:
                n_override += 1
        else:
            pick = cands[0]
        reps.append({**pick, "stratum": question_type(pick["query"])})

    print(f"[select] {len(reps)} articles (one question each); "
          f"{len(anchors)} anchor certainty units ({n_override} replace the "
          f"smallest-qid choice)")

    if len(reps) < n_q:
        raise SystemExit(f"[FATAL] only {len(reps)} articles, need {n_q}")

    selected, n_h, N_h = sample_strata(
        reps, stratum_of=lambda r: r["stratum"], n=n_q, seed=args.seed,
        id_of=lambda r: r["qid"], reserved_ids=set(anchors))
    assert len(selected) == n_q and sum(n_h.values()) == n_q
    assert len({r["qid"] for r in selected}) == n_q
    assert set(anchors) <= {r["qid"] for r in selected}

    # ---- distractor pool: every in-band paragraph we saw, deduped by text --
    # `paras_by_article` keeps <=4 paragraphs for ~6,930 articles. Gold
    # paragraphs that were not among those first four are added explicitly.
    all_paras: list[dict] = []
    seen_text: set[str] = set()
    for title in sorted(paras_by_article):
        for p in paras_by_article[title]:
            if p["text"] in seen_text:
                continue
            seen_text.add(p["text"])
            all_paras.append({"title": title, **p})
    for q in pool:
        if q["para"] in seen_text:
            continue
        seen_text.add(q["para"])
        all_paras.append({"title": q["title"], "text": q["para"],
                          "heading": q["heading"], "level": q["level"]})
    print(f"[corpus] distractor pool: {len(all_paras)} distinct paragraphs "
          f"over {len({p['title'] for p in all_paras})} articles")

    # ---- draw 9 distractors per question from OTHER articles --------------
    # Cross-question reuse is allowed (and necessary: 1,000 x 9 > pool size),
    # but within one question the 9 are distinct paragraphs and none comes from
    # the gold article. Per-question RNG keeps the draw stable if the question
    # order changes.
    draws: dict[str, list[dict]] = {}
    for q in sorted(selected, key=lambda x: x["qid"]):
        rng = random.Random(f"{args.seed}:distract:{q['qid']}")
        cand = [p for p in all_paras if p["title"] != q["title"]]
        if len(cand) < N_DISTRACTORS:
            raise SystemExit(f"[FATAL] only {len(cand)} distractors for {q['qid']}")
        draws[q["qid"]] = rng.sample(cand, N_DISTRACTORS)

    # ---- assemble the global corpus (first-appearance order) --------------
    chunks: list[dict] = []
    by_text: dict[str, int] = {}
    test_set: list[dict] = []
    for q in sorted(selected, key=lambda x: x["qid"]):
        gold_id = make_chunk(chunks, by_text, q["title"], q["para"],
                             q["heading"], q["level"])
        for d in draws[q["qid"]]:
            make_chunk(chunks, by_text, d["title"], d["text"],
                       d["heading"], d["level"])
        test_set.append({
            "qid": q["qid"], "query": q["query"], "answer": q["answer"],
            "type": "single_hop", "level": "n/a",
            "relevant": [q["title"]], "gold_chunk_ids": [gold_id],
            "stratum": q["stratum"],
        })

    integrity_guards(chunks, test_set, n_q, require_unique_titles=False)
    for t in test_set:
        gid = t["gold_chunk_ids"][0]
        assert chunks[gid]["title"] == t["relevant"][0]

    # ---- write ------------------------------------------------------------
    P.index.mkdir(parents=True, exist_ok=True)
    P.bench.mkdir(parents=True, exist_ok=True)
    (P.index / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    (P.bench / "test_set.json").write_text(
        json.dumps(test_set, ensure_ascii=False, indent=1), encoding="utf-8")

    stats = corpus_stats(chunks, test_set, n_q)
    old_path = FROZEN_NQ_BENCH / "test_set.json"
    old_qids = ({x["qid"] for x in json.load(open(old_path, encoding="utf-8"))}
                if old_path.exists() else set())
    overlap = sorted({t["qid"] for t in test_set} & old_qids)

    summary = {
        "dataset": P.slug, "source": "google-research-datasets/natural_questions",
        "split": "validation", "seed": args.seed,
        "sampling": "proportional stratified SRS without replacement",
        "shards_read": n_shards, "shards_bytes": total_bytes,
        "rows_scanned": rows,
        "funnel": dict(F),
        "usable_questions": len(pool),
        "distinct_articles_usable": len(reps),
        "n_questions": n_q, "n_distractors_per_q": N_DISTRACTORS,
        "n_chunks": len(chunks),
        "distinct_articles_in_corpus": len({c["title"] for c in chunks}),
        "min_para_chars": MIN_PARA_CHARS, "max_para_chars": MAX_PARA_CHARS,
        "max_answer_words": MAX_ANSWER_WORDS,
        "heading_populated": True,
        "strata": {h: {"N_h": N_h[h], "n_h": n_h[h]} for h in sorted(N_h)},
        "certainty_units": anchors,
        "anchor_overrides_min_qid": n_override,
        "overlap_with_old_300": len(overlap),
        **stats,
        "notes": [
            "Gold = annotator 0's long_answer candidate, filtered to top_level=True.",
            "Only short_answers questions are kept; the 95 yes/no questions are "
            "excluded (different answer type, too few to form a table row).",
            "1k corpus is a GLOBAL DEDUP union: one gold paragraph + 9 distractors "
            "per question, distractors reusable across questions, multiple "
            "paragraphs per article allowed. The frozen 300 used 3,000 distinct "
            "articles; 1,000 questions would have needed 10,000 and the split has "
            "6,930, so the construction necessarily changed.",
            "section_heading/heading_level carry real NQ section headings.",
            "type='single_hop' and level='n/a' are informational only.",
        ],
    }
    (P.bench / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    write_manifest(
        P.bench / "sampling_manifest.json",
        dataset=P.slug, seed=args.seed, target_n=n_q, n_h=n_h, N_h=N_h,
        extra={
            "stratification": "first word of the question in {who, what, when, "
                              "where, how, which, why}; all others -> 'other'",
            "candidate_pool": len(reps),
            "sampling_unit": "one question per article (smallest qid; a frozen "
                             "L2 anchor overrides the choice for its article)",
            "excluded": {
                "rule": "the NQ funnel (top_level gold, short answer in gold, "
                        "not in question, paragraph in [200,5000] chars, answer "
                        "<=10 words, no CJK); see funnel in build_summary.json",
            },
            "certainty_units": {
                "count": len(anchors), "qids": anchors,
                "source": str(FROZEN_NQ_TARGETS.relative_to(ROOT)),
                "overrides_smallest_qid": n_override,
            },
            "old_300_overlap": {
                "path": str(old_path.relative_to(ROOT)) if old_path.exists() else None,
                "n_overlap": len(overlap), "qids": overlap,
            },
            "corpus": {
                "policy": "global dedup union; distractors reused across "
                          "questions; multiple paragraphs per article allowed",
                "n_chunks": len(chunks),
                "distinct_articles": len({c["title"] for c in chunks}),
                "distractor_pool_paragraphs": len(all_paras),
                "n_distractors_per_question": N_DISTRACTORS,
            },
            "test_set_sha256": sha256_file(P.bench / "test_set.json"),
            "chunks_sha256": sha256_file(P.index / "chunks.json"),
        })

    print("\n===== strata (proportional allocation) =====")
    print(f"  {'stratum':10s} {'N_h':>6s} {'n_h':>5s}  {'share':>7s}")
    for h in sorted(N_h):
        print(f"  {h:10s} {N_h[h]:>6d} {n_h[h]:>5d}  {n_h[h]/n_q:>7.3%}")
    report(P, F, chunks, test_set, n_q, stats)
    print(f"  certainty units      : {len(anchors)} (overrides: {n_override})")
    print(f"  old-300 overlap      : {len(overlap)} qids")
    print(f"[OK] wrote {P.index / 'chunks.json'}")
    print(f"[OK] wrote {P.bench / 'test_set.json'}")
    print(f"[OK] wrote {P.bench / 'sampling_manifest.json'}")
    return 0


def report(P, F, chunks, test_set, n_q, stats):
    print("\n===== funnel =====")
    for k in ("rows", "has_long_answer", "gold_is_top_level", "has_short_answer",
              "answer_in_gold_para", "answer_not_in_question", "gold_para_in_band",
              "answer_le_max_words", "ascii_clean"):
        print(f"  {k:24s}: {F.get(k, 0)}")
    print("\n===== corpus =====")
    print(f"  questions           : {len(test_set)}")
    print(f"  chunks              : {len(chunks)}  "
          f"(distinct titles: {len({c['title'] for c in chunks})})")
    print(f"  chunk chars         : min={stats['chunk_chars']['min']} "
          f"p10={stats['chunk_chars']['p10']} p50={stats['chunk_chars']['p50']} "
          f"p90={stats['chunk_chars']['p90']} max={stats['chunk_chars']['max']}")
    print(f"  answer words        : min={stats['answer_words']['min']} "
          f"p50={stats['answer_words']['p50']} "
          f"p90={stats['answer_words']['p90']} max={stats['answer_words']['max']}")
    print(f"  query words         : p50={stats['query_words']['p50']} "
          f"p90={stats['query_words']['p90']} max={stats['query_words']['max']}")

    if HOTPOT_CHUNKS.exists():
        hp = json.load(open(HOTPOT_CHUNKS, encoding="utf-8"))
        hc = sorted(c["char_count"] for c in hp)
        m = len(hc)
        hq = lambda p: hc[min(m - 1, int(m * p))]
        print(f"\n  HotpotQA reference  : n={m} p10={hq(.1)} p50={hq(.5)} "
              f"p90={hq(.9)} max={hc[-1]} (distinct titles: "
              f"{len({c['title'] for c in hp})})")


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="nq_en")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-questions", type=int, default=None,
                    help=f"questions to sample (default: 1,000 for *_1k slugs, "
                         f"{N_QUESTIONS} otherwise)")
    ap.add_argument("--max-shards", type=int, default=0,
                    help="debug: only read the first N shards (0 = all)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stratify", dest="stratify", action="store_true",
                      default=None,
                      help="proportional stratified SRS + global dedup corpus "
                           "(default: on for *_1k slugs)")
    mode.add_argument("--no-stratify", dest="stratify", action="store_false",
                      help="legacy 300-question construction")
    args = ap.parse_args()
    P = resolve(args.dataset)
    if args.n_questions is None:
        args.n_questions = 1000 if P.slug.endswith("_1k") else N_QUESTIONS

    stratified = args.stratify
    if stratified is None:
        stratified = P.slug.endswith("_1k")
    if not stratified and P.slug.endswith("_1k"):
        raise SystemExit(
            "[FATAL] refusing to write a 1k NQ benchmark with the legacy "
            "distinct-article construction (it needs 10,000 articles). "
            "Pass --stratify.")

    shards = sorted(P.raw.glob("validation-*.parquet"))
    if not shards:
        print(f"[FATAL] no NQ shards under {P.raw}\n"
              f"        expected validation-0000N-of-00007.parquet", file=sys.stderr)
        return 2
    pool, paras_by_article, F, rows, n_shards, total_bytes = scan(
        shards, args.max_shards)

    if stratified:
        return build_stratified(args, P, pool, paras_by_article, F, rows,
                                n_shards, total_bytes)
    return build_legacy(args, P, pool, paras_by_article, F, rows, n_shards,
                        total_bytes)


if __name__ == "__main__":
    sys.exit(main())
