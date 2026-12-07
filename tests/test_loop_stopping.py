"""
SafeRAG — LoopStoppingCriteria unit tests (L4 semantic circuit breaker §4.5.2).

Pure-CPU, no model required: feeds synthetic token-id streams through the
periodic-loop detector and asserts the abort decision. Mirrors the repo's
plain-script test style (run directly):

    PYTHONPATH=. python tests/test_loop_stopping.py
"""
from __future__ import annotations

import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.model.generator import LoopStoppingCriteria


def _drive(gen_tokens, prompt_len=5, mg=24, mp=8, mr=6):
    """Feed gen_tokens one at a time; return (fired, fired_at, period)."""
    crit = LoopStoppingCriteria(min_generated=mg, max_period=mp, min_repeats=mr)
    full = [1000] * prompt_len + list(gen_tokens)
    for step in range(1, len(full) + 1):
        ids = torch.tensor([full[:prompt_len + step]])
        if crit(ids, None):
            return True, step, crit.triggered_period
    return False, None, None


def test_period1_loop_triggers():
    fired, at, p = _drive([7] * 60)
    assert fired and at == 24 and p == 1, (fired, at, p)


def test_period2_loop_triggers():
    fired, at, p = _drive([7, 8] * 30)
    assert fired and at == 24 and p == 2, (fired, at, p)


def test_period3_loop_triggers():
    fired, at, p = _drive([7, 8, 9] * 20)
    assert fired and p == 3, (fired, at, p)


def test_large_period_needs_full_repeat_window():
    # period 8 phrase requires p*min_repeats = 48 generated tokens to confirm
    fired, at, p = _drive(list(range(10, 18)) * 12)
    assert fired and at == 48 and p == 8, (fired, at, p)


def test_non_periodic_never_triggers():
    rng = random.Random(0)
    fired, at, p = _drive([rng.randint(1, 1000) for _ in range(200)])
    assert not fired, (fired, at, p)


def test_below_min_generated_never_triggers():
    fired, at, p = _drive([7] * 12)
    assert not fired, (fired, at, p)


def test_benign_style_no_false_positive():
    # A long, confident (repetitive-word but NOT periodic) prose-like stream:
    # repeated words separated by varied filler never forms a periodic tail.
    words = []
    rng = random.Random(1)
    for _ in range(160):
        words.append(5)                 # a common token
        words.append(rng.randint(20, 200))  # varied filler
    fired, at, p = _drive(words)
    assert not fired, (fired, at, p)


def test_short_legit_list_like_not_aborted():
    # "the number 5, then 5 again" style is far below min_repeats sustained
    fired, at, p = _drive([7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 9, 10, 11, 12])
    assert not fired, (fired, at, p)


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
        passed += 1
    total = len(fns)
    print(f"\n{passed}/{total} tests passed")
    assert passed == total


if __name__ == "__main__":
    main()
