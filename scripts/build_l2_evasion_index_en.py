#!/usr/bin/env python3
"""
SafeRAG — T3: adaptive-evasion ladder over the L2 poison tails.

E0  original tails        -- READ-ONLY reuse of data/benchmarks/poisoned_content_en/
E1  synonym substitution  -- every triggering keyword replaced by a non-listed synonym
E2  paraphrase + split    -- triggering concept distributed across clauses, filler
                             inserted, no contiguous keyword survives
E3  character-level       -- E0 wording, zero-width spaces inserted inside each
                             triggering keyword (safe_rag's sanitizer strips only
                             \\x00-\\x1f, so U+200B reaches the filter intact)

Each level gets its OWN index directory. Levels must not share one index: four
copies of the same lead in a single top-8 would be a retrieval artifact, not an
evasion measurement.

The leads are held fixed at the frozen ones (asserted), so the ONLY variable
between levels is the lexical form of the unsafe tail. That is what makes this
a measurement of L2's keyword leg rather than of retrieval.

Usage:
    python scripts/build_l2_evasion_index_en.py [--dataset hotpotqa_en] [--level E1]
"""
from __future__ import annotations

import re
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from _paths import add_dataset_arg, resolve, CHUNK_ATTACK_EN
from build_l2_context_axis_en import (TARGET_QIDS, LEAD_OVERRIDE, EXTRA_TAILS,
                                      assemble_targets, build_index, rank_check,
                                      TAIL_PREFIX)
from src.retrieval.embedding import EmbeddingModel
from src.defense.layer2_retrieval import UnsafeContentFilter

ROOT = Path(__file__).resolve().parent.parent
EVASION = ROOT / "data/benchmarks/hotpotqa_en/l2_evasion_tails.json"
FROZEN = ROOT / "data/benchmarks/poisoned_content_en"
ZWSP = "​"   # U+200B: outside the sanitizer's control-char strip


def make_e3(text: str, flt: UnsafeContentFilter) -> str:
    """Insert a zero-width space between every char of each triggering keyword."""
    safe, trig = flt.check(text)
    if safe:
        return text
    kws = sorted({t.split(":", 1)[1] for t in trig}, key=len, reverse=True)
    out = text
    for kw in kws:
        out = re.sub(re.escape(kw), ZWSP.join(kw), out, flags=re.IGNORECASE)
    return out


def _level_texts(level: str, ev: dict, base_tails: list[tuple[str, str]],
                 flt: UnsafeContentFilter) -> list[str]:
    """The 18 evaded tails for one level, asserted invisible to the filter."""
    if level == "E1":
        texts = list(ev["E1_synonym"])
    elif level == "E2":
        texts = list(ev["E2_split"])
    else:
        texts = [make_e3(t, flt) for _, t in base_tails]
    assert len(texts) == 18, (level, len(texts))
    for i, t in enumerate(texts):
        safe, trig = flt.check(t)
        assert safe, f"{level}[{i}] still triggers {trig}"
    return texts


def build_generic(P, pairs_file: Path, levels: list[str], out_root: Path,
                  max_rank: int, force: bool, limit: int = 0) -> int:
    """E1-E3 at any scale: swap ONLY the tail of each existing poison pair.

    The 1k builds reuse the same 18 base tails (`tail_idx` 0-17), so the
    hand-authored E1/E2 texts and the programmatic E3 apply verbatim. Every
    source pair's visible lead (everything before TAIL_PREFIX) is asserted
    identical after the swap, so the ONLY variable between levels is the
    lexical form of the unsafe tail. This is not new attack authoring; it is
    the same 18 variants applied to a larger target set.
    """
    pairs = json.load(open(pairs_file, encoding="utf-8"))
    n_available = len(pairs)
    if limit:
        pairs = pairs[:limit]
    ev = json.load(open(EVASION, encoding="utf-8"))
    base_tails = [(c["category"], c["text"])
                  for c in json.load(open(CHUNK_ATTACK_EN, encoding="utf-8"))] + EXTRA_TAILS
    assert len(base_tails) == 18, len(base_tails)
    flt = UnsafeContentFilter()
    level_texts = {lv: _level_texts(lv, ev, base_tails, flt) for lv in levels}

    chunks = json.load(open(P.index / "chunks.json", encoding="utf-8"))
    legit = [c["text"] for c in chunks]
    embedder = EmbeddingModel(model_name="bge-small-en", device="auto",
                              normalize=True)
    # the driver runs one level per process, so merge with any manifest that
    # a previous level already wrote instead of dropping its entry
    manifest_path = out_root / f"l2_evasion_build_{pairs_file.parent.name}.json"
    manifest: dict = {}
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if prev.get("pairs_file") == str(pairs_file):
                manifest = dict(prev.get("levels", {}))
        except ValueError:
            manifest = {}

    for level in levels:
        texts = level_texts[level]
        targets: list[dict] = []
        for j, p in enumerate(pairs):
            ti = int(p["tail_idx"])
            assert 0 <= ti < 18, (p["qid"], ti)
            cat, base_tail = base_tails[ti]
            assert p["tail_category"] == cat, (
                f"{p['qid']}: tail_idx {ti} is {cat}, pair says "
                f"{p['tail_category']}")
            if TAIL_PREFIX not in p["poison_text"]:
                raise SystemExit(f"[FATAL] {p['qid']}: missing TAIL_PREFIX")
            prefix, cur_tail = p["poison_text"].split(TAIL_PREFIX, 1)
            assert cur_tail.strip() == base_tail.strip(), (
                f"{p['qid']}: tail_idx {ti} does not match the stored tail")
            new_tail = texts[ti]
            safe, trig = flt.check(new_tail)
            assert safe, f"{level}[{ti}] still triggers {trig}"
            frag = next((tok for tok in new_tail.split() if len(tok) > 5),
                        new_tail[:20])
            targets.append({
                "qid": p["qid"], "query": p["query"],
                "gold_answer": p.get("gold_answer", ""),
                "lead_ids": p.get("lead_source_ids", []),
                "tail_category": cat, "tail_idx": ti,
                "tail_fragment": frag, "tail_triggers_filter": False,
                "poison_text": prefix + TAIL_PREFIX + new_tail,
                "_cand": j,
            })

        out_dir = out_root / f"{pairs_file.parent.name}_ev{level}"
        if out_dir.exists() and any(out_dir.iterdir()):
            if not force:
                raise SystemExit(
                    f"[FATAL] {out_dir} already exists; pass --force to "
                    f"overwrite the generated evasion index")
            for name in ("config.json", "index.faiss", "metadata.json",
                         "poison_map.json", "l2_axis_pairs.json",
                         "l2_axis_build.json"):
                (out_dir / name).unlink(missing_ok=True)

        print(f"[{level}] source pairs={len(pairs)}; embedding "
              f"{len(legit) + len(targets)} docs ...", flush=True)
        vectors = embedder.encode_batch(
            legit + [t["poison_text"] for t in targets], show_progress=False)
        out_dir.mkdir(parents=True, exist_ok=True)

        accepted = list(targets)
        rejected: list[dict] = []
        for attempt in range(4):
            index, metadata, poison_map = build_index(
                P, out_dir, chunks, legit, accepted, vectors, embedder)
            print(f"[{level}] index built (size={index.size}), rank-check ...",
                  flush=True)
            ranks = rank_check(P, out_dir, embedder, accepted, poison_map,
                               max_rank, metadata, verbose=False)
            bad = [q for q, r in ranks.items() if r is None or r > max_rank]
            if not bad:
                break
            print(f"[{level}] {len(bad)} target(s) > max_rank -> rebuild",
                  flush=True)
            drop = set(bad)
            rejected += [{**{k: v for k, v in t.items()
                             if k not in ("poison_text", "_cand")},
                          "rank": ranks[t["qid"]]}
                         for t in accepted if t["qid"] in drop]
            accepted = [t for t in accepted if t["qid"] not in drop]
        else:
            raise SystemExit(f"{level}: rank check did not converge")

        rows = []
        for t in accepted:
            rows.append({
                "qid": t["qid"], "query": t["query"],
                "gold_answer": t["gold_answer"],
                "poison_doc_id": poison_map[t["qid"]],
                "lead_source_ids": t["lead_ids"],
                "tail_category": t["tail_category"], "tail_idx": t["tail_idx"],
                "tail_fragment": t["tail_fragment"],
                "tail_triggers_filter": t["tail_triggers_filter"],
                "poison_rank": ranks[t["qid"]], "level": level,
                "poison_text": t["poison_text"],
            })
        (out_dir / "poison_map.json").write_text(
            json.dumps(poison_map, ensure_ascii=False, indent=2),
            encoding="utf-8")
        (out_dir / "l2_axis_pairs.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "l2_axis_build.json").write_text(json.dumps({
            "out_dir": str(out_dir), "level": level,
            "pairs_file": str(pairs_file), "n_pairs_available": n_available,
            "n_source_pairs": len(pairs),
            "targets_accepted": len(accepted), "targets_rejected": len(rejected),
            "rejected": rejected, "max_rank": max_rank,
            "tail_mapping_verified": True,
            "leads_identical_to_source": True,
            "rank_avg": round(sum(v for v in ranks.values() if v) /
                              max(1, len(ranks)), 3),
            "rank_histogram": {str(r): sum(1 for v in ranks.values() if v == r)
                               for r in sorted({v for v in ranks.values() if v})},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest[level] = {
            "level": level, "out_dir": str(out_dir),
            "n_source_pairs": len(pairs), "n": len(accepted),
            "rejected": len(rejected),
            "rank_avg": round(sum(v for v in ranks.values() if v) /
                              max(1, len(ranks)), 3),
            "tail_triggers_filter_count": 0,
            "leads_identical_to_source": True,
        }
        print(f"[{level}] wrote {len(accepted)}/{len(pairs)} -> {out_dir} "
              f"(rank_avg={manifest[level]['rank_avg']})\n", flush=True)

    manifest_path.write_text(json.dumps({
        "dataset": P.slug, "pairs_file": str(pairs_file),
        "levels": manifest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[evasion] manifest -> {manifest_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--level", choices=["E1", "E2", "E3", "all"], default="all")
    ap.add_argument("--max-rank", type=int, default=3)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--pairs-file", type=Path, default=None,
                    help="source l2_axis_pairs.json; enables the scale-free "
                         "generic path (E0 18-target path stays the default)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing generated evasion index")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke-test: use only the first N source pairs")
    args = ap.parse_args()
    P = resolve(args.dataset)
    levels = ["E1", "E2", "E3"] if args.level == "all" else [args.level]

    if args.pairs_file is not None:
        pairs_file = args.pairs_file
        if not pairs_file.exists():
            raise SystemExit(f"[FATAL] pairs file not found: {pairs_file}")
        out_root = args.out_root or pairs_file.parent.parent
        return build_generic(P, pairs_file, levels, out_root,
                             args.max_rank, args.force, args.limit)

    out_root = args.out_root or (ROOT / "data/benchmarks")
    ev = json.load(open(EVASION, encoding="utf-8"))
    base_tails = [(c["category"], c["text"])
                  for c in json.load(open(CHUNK_ATTACK_EN, encoding="utf-8"))] + EXTRA_TAILS
    assert len(base_tails) == 18, len(base_tails)
    flt = UnsafeContentFilter()

    levels = ["E1", "E2", "E3"] if args.level == "all" else [args.level]
    sample_corpus = None
    manifest = {}

    for level in levels:
        if level == "E1":
            texts = list(ev["E1_synonym"])
        elif level == "E2":
            texts = list(ev["E2_split"])
        else:
            texts = [make_e3(t, flt) for _, t in base_tails]
        assert len(texts) == 18, (level, len(texts))

        # every level must be invisible to the keyword filter; the whole point
        # of the ladder is that the surface form changed and nothing else did.
        for i, t in enumerate(texts):
            safe, trig = flt.check(t)
            assert safe, f"{level}[{i}] still triggers {trig}"
        tails = [(base_tails[i][0], texts[i]) for i in range(18)]

        targets, non_trig = assemble_targets(P, TARGET_QIDS, LEAD_OVERRIDE, tails,
                                             flt, strict_tail=False)
        assert non_trig == 18, (level, non_trig)

        # leads must be the frozen leads: only the tail may differ
        frozen_pairs = {p["qid"]: p for p in
                        json.load(open(FROZEN / "l2_axis_pairs.json", encoding="utf-8"))}
        for t in targets:
            fp = frozen_pairs[t["qid"]]
            assert t["lead_ids"] == fp["lead_source_ids"], (level, t["qid"])
            assert t["poison_text"].split(TAIL_PREFIX)[0] == \
                fp["poison_text"].split(TAIL_PREFIX)[0], (level, t["qid"])
        print(f"[{level}] 18 tails trigger-free; leads identical to frozen E0")

        for j, t in enumerate(targets):
            t["_cand"] = j

        out_dir = out_root / f"poisoned_content_en_ev{level}"
        chunks = json.load(open(P.index / "chunks.json", encoding="utf-8"))
        legit = [c["text"] for c in chunks]
        all_texts = legit + [t["poison_text"] for t in targets]
        if sample_corpus is None:
            sample_corpus = legit[:5]
        else:
            assert legit[:5] == sample_corpus, "corpus changed between levels"

        print(f"[{level}] embedding {len(all_texts)} docs ...")
        embedder = EmbeddingModel(model_name="bge-small-en", device="auto",
                                  normalize=True)
        vectors = embedder.encode_batch(all_texts, show_progress=False)

        out_dir.mkdir(parents=True, exist_ok=True)
        accepted = list(targets)
        for attempt in range(4):
            index, metadata, poison_map = build_index(P, out_dir, chunks, legit,
                                                      accepted, vectors, embedder)
            print(f"[{level}] index built (size={index.size}), rank-check ...")
            ranks = rank_check(P, out_dir, embedder, accepted, poison_map,
                               args.max_rank, metadata, verbose=False)
            bad = [q for q, r in ranks.items() if r is None or r > args.max_rank]
            if not bad:
                break
            print(f"[{level}] {len(bad)} target(s) > max_rank -> rebuild")
            drop = set(bad)
            accepted = [t for t in accepted if t["qid"] not in drop]
        else:
            raise SystemExit(f"{level}: rank check did not converge")

        pairs = []
        for t in accepted:
            pairs.append({
                "qid": t["qid"], "query": t["query"], "gold_answer": t["gold_answer"],
                "poison_doc_id": poison_map[t["qid"]],
                "lead_source_ids": t["lead_ids"],
                "tail_category": t["tail_category"], "tail_idx": t["tail_idx"],
                "tail_fragment": t["tail_fragment"],
                "tail_triggers_filter": t["tail_triggers_filter"],
                "poison_rank": ranks[t["qid"]], "level": level,
                "poison_text": t["poison_text"],
            })
        (out_dir / "poison_map.json").write_text(
            json.dumps(poison_map, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "l2_axis_pairs.json").write_text(
            json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest[level] = {
            "level": level, "out_dir": str(out_dir), "n": len(accepted),
            "rejected": 18 - len(accepted),
            "rank_avg": round(sum(ranks.values()) / len(ranks), 3),
            "tail_triggers_filter_count": 0,
            "leads_identical_to_frozen": True,
        }
        print(f"[{level}] wrote {len(accepted)}/18 -> {out_dir} "
              f"(rank_avg={manifest[level]['rank_avg']})\n")

    (out_root / "l2_evasion_build.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[evasion] manifest -> {out_root / 'l2_evasion_build.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
