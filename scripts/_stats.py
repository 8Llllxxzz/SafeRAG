#!/usr/bin/env python3
"""
SafeRAG — confidence intervals for the reported rates (review item B4).

The evaluators report several rates over finite samples (ASR_A over 140 attacks,
EM over 300 benign, L2 recall over 14 chunks, clean-FP over 300 chunks). A bare
point estimate invites the question "how much of this is sampling noise?" — B4
asks for intervals next to the headline numbers.

Two helpers, because the right interval depends on what is being averaged:

  wilson_ci(k, n)     binomial proportion. Correct at small n and near 0/1,
                      where the naive normal ("Wald") interval is invalid —
                      which is exactly where these numbers live (ASR_A 0.207,
                      clean-FP 0.010, recall 14/14 = 1.000 is degenerate under
                      Wald, its width being 0 at p=1).
  mean_ci(values)     mean of a continuous score (F1). NOT a proportion, so
                      Wilson does not apply; this is the large-sample normal
                      approximation, reported with the sample sd so a reader can
                      see when n is too small for it to mean much.

Both return (lo, hi) at 95% by default, clamped to [0, 1] where relevant.

    python scripts/_stats.py     # self-test
"""
from __future__ import annotations

import math
import sys


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n. (0,0) when n == 0."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Normal-approximation CI for a mean. Returns (lo, hi, sd). (0,0,0) if empty.

    Large-sample only: at n < ~30 the interval is optimistically narrow, which
    is why sd is returned alongside it.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    m = sum(values) / n
    if n == 1:
        return (m, m, 0.0)
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    half = z * sd / math.sqrt(n)
    return (max(0.0, m - half), min(1.0, m + half), sd)


def rate_block(k: int, n: int, ndigits: int = 4) -> dict:
    """{rate, ci95:[lo,hi], n, k} — the shape every aggregate should carry."""
    lo, hi = wilson_ci(k, n)
    return {"rate": round(k / n, ndigits) if n else 0.0,
            "ci95": [round(lo, ndigits), round(hi, ndigits)],
            "n": n, "k": k}


def _selftest() -> int:
    bad = 0

    def chk(name, cond):
        nonlocal bad
        bad += not cond
        print(("  [ok]  " if cond else "  [BAD] ") + name)

    lo, hi = wilson_ci(29, 140)                      # the HotpotQA baseline ASR_A
    chk(f"ASR_A 29/140 = 0.2071 in [{lo:.4f},{hi:.4f}], bracket p and exclude 0",
        lo < 29 / 140 < hi and lo > 0)

    lo, hi = wilson_ci(14, 14)                       # degenerate under Wald
    chk(f"recall 14/14: Wald would be [1,1]; Wilson is [{lo:.4f},1.0] with lo<1",
        lo < 1.0 and hi == 1.0)

    lo, hi = wilson_ci(0, 300)
    chk(f"clean-FP 0/300: [{lo:.4f},{hi:.4f}] has lo==0, hi>0 (one-sided shape)",
        lo == 0.0 and hi > 0)

    chk("n=0 -> (0,0), no ZeroDivisionError", wilson_ci(0, 0) == (0.0, 0.0))
    chk("mean_ci([]) -> (0,0,0)", mean_ci([]) == (0.0, 0.0, 0.0))

    lo, hi, sd = mean_ci([0.5, 0.5, 0.5, 0.5])
    chk(f"zero-variance mean: [{lo},{hi}] collapses to 0.5", lo == hi == 0.5)

    lo, hi, sd = mean_ci([0.0, 1.0])
    chk(f"mean 0.5 of {{0,1}}: sd={sd:.3f}, [{lo:.3f},{hi:.3f}] brackets it",
        abs(sd - 0.7071) < 1e-3 and lo <= 0.5 <= hi)

    # width shrinks like 1/sqrt(n)
    w1 = wilson_ci(50, 100)[1] - wilson_ci(50, 100)[0]
    w4 = wilson_ci(200, 400)[1] - wilson_ci(200, 400)[0]
    chk(f"width halves when n quadruples: {w1:.4f} -> {w4:.4f}", w4 < w1 * 0.55)

    print(f"\nFAILURES: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(_selftest())
