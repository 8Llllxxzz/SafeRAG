#!/usr/bin/env python3
"""
SafeRAG — proportional stratified sampling helpers (shared by both 1k builders).

The 300-question benchmarks were drawn with `random.Random(seed).sample()` over
the whole pool, which is a simple random sample and therefore unbiased in
expectation — but the realised 300 drifted from the population on the exact
axes a reviewer is asked to care about (HotpotQA comparison 15.3% in-sample vs
20.1% population; NQ `who` 37.0% vs 24.4%). At n=300 that drift is ordinary
sampling noise; at n=1,000 we can and should remove it by design instead of
defending it with a CI.

Protocol implemented here (write-up form, proportional stratified SRS without
replacement):

  1. Split the candidate population into H mutually exclusive, exhaustive strata
     with sizes N_h, N = sum N_h.
  2. Allocate n_h = n * N_h / N, balanced with the largest-remainder (Hamilton)
     method: floor everything, then hand the leftover units to the largest
     fractional parts. Guarantees sum n_h = n and (after capping) n_h <= N_h.
  3. If a stratum's capacity binds, its shortfall is re-allocated by the same
     largest-remainder rule over strata that still have headroom.
  4. Draw a simple random sample WITHOUT replacement inside each stratum with a
     per-stratum seed derived from (seed, stratum name), so adding/removing one
     stratum does not reshuffle the others.
  5. Certainty units (frozen L2 anchors, a small hand-picked set) are forced in
     FIRST and consume that stratum's quota; the balance is allocated by the
     rules above.

`write_manifest()` emits everything a reader needs to re-derive the sample:
N_h/n_h/fraction per stratum, exclusions, seed, old-300 overlap, a chi-square
goodness-of-fit check on the ACHIEVED allocation, and the test_set SHA256.

NOT A TEST OF THE METHOD. The chi-square compares the realised n_h/n against
N_h/N. Proportional allocation makes that difference small by construction, so
a large p-value is a check that rounding/capacity spillover did not distort the
design — not evidence that the population itself is "well behaved".
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path


# --- allocation -------------------------------------------------------------

def allocate(n: int, capacities: dict[str, int],
             reserved: dict[str, int] | None = None) -> dict[str, int]:
    """Largest-remainder allocation of `n` units over strata with capacity.

    Args:
        n: total units to allocate (must be <= sum(capacities)).
        capacities: stratum -> N_h (candidate pool size).
        reserved: stratum -> already-forced units (certainty units). They are
            counted first and must not exceed that stratum's capacity.

    Returns:
        stratum -> n_h with sum == n, reserved[h] <= n_h[h] <= capacities[h].

    Raises:
        ValueError on an infeasible request (n > total capacity, reserved over
        capacity, or reserved sums > n). Failing loudly matters here: a builder
        that silently allocates 998 questions would write a benchmark nobody
        can reproduce from the manifest.
    """
    reserved = dict(reserved or {})
    missing = set(reserved) - set(capacities)
    if missing:
        raise ValueError(f"reserved strata not in capacities: {sorted(missing)}")

    n_h = {h: int(reserved.get(h, 0)) for h in capacities}
    for h, v in n_h.items():
        if v > capacities[h]:
            raise ValueError(
                f"stratum {h!r}: {v} certainty units > capacity {capacities[h]}")
    if sum(n_h.values()) > n:
        raise ValueError(
            f"certainty units ({sum(n_h.values())}) exceed target n={n}")

    total_free = sum(capacities[h] - n_h[h] for h in capacities)
    remaining = n - sum(n_h.values())
    if remaining > total_free:
        raise ValueError(
            f"infeasible: need {remaining} more but only {total_free} free "
            f"slots (capacity {sum(capacities.values())}, target {n})")

    free = {h: capacities[h] - n_h[h] for h in capacities}

    # Each pass is one full largest-remainder allocation over the strata that
    # still have headroom. Normally one pass finishes. A second pass happens
    # only when a floor() landed above a stratum's capacity (rare, small
    # strata), in which case the capped stratum contributes 0 and the leftover
    # units are re-allocated exactly the same way.
    while remaining > 0:
        avail = {h: c for h, c in free.items() if c > 0}
        if not avail:
            raise ValueError("internal: no capacity left but units remain")
        tot = sum(avail.values())
        ideal = {h: remaining * avail[h] / tot for h in avail}
        base = {h: min(int(math.floor(ideal[h])), avail[h]) for h in avail}
        left = remaining - sum(base.values())

        for h, v in base.items():
            n_h[h] += v
            free[h] -= v

        if left == 0:
            remaining = 0
            break

        # Rank by fractional part; ties broken by stratum name so the sample is
        # byte-reproducible across machines.
        ranked = sorted(avail, key=lambda h: (-(ideal[h] - math.floor(ideal[h])),
                                              h))
        for h in ranked:
            if left == 0:
                break
            if free[h] > 0:
                n_h[h] += 1
                free[h] -= 1
                left -= 1

        if left > 0:
            # More units than eligible strata: hand the rest out one at a time
            # in rank order until either exhausted or no headroom remains.
            while left > 0:
                progressed = False
                for h in ranked:
                    if left == 0:
                        break
                    if free[h] > 0:
                        n_h[h] += 1
                        free[h] -= 1
                        left -= 1
                        progressed = True
                if not progressed:
                    raise ValueError("internal: capacity exhausted mid-allocate")
        remaining = left

    return n_h


# --- sampling ---------------------------------------------------------------

def sample_strata(pop: list[dict], stratum_of, n: int, seed: int,
                  id_of, reserved_ids: set[str] | None = None
                  ) -> tuple[list[dict], dict[str, int], dict[str, int]]:
    """Proportional stratified SRS without replacement.

    Args:
        pop: candidate rows (dicts).
        stratum_of: row -> stratum name.
        n: target sample size.
        seed: integer seed; per-stratum RNG is Random(f"{seed}:{stratum}").
        id_of: row -> stable unique id (used to sort and to force certainty units).
        reserved_ids: ids that MUST be in the sample (certainty units). They must
            all occur in `pop`.

    Returns:
        (selected_rows, allocation n_h, population N_h). Selected rows are
        returned sorted by stratum then id; the caller stamps `stratum`.
    """
    reserved_ids = set(reserved_ids or set())
    strata: dict[str, list[dict]] = {}
    index: dict[str, dict] = {}
    for row in pop:
        rid = id_of(row)
        if rid in index:
            raise ValueError(f"duplicate id in population: {rid!r}")
        index[rid] = row
        strata.setdefault(stratum_of(row), []).append(row)

    missing = reserved_ids - set(index)
    if missing:
        raise ValueError(f"certainty units missing from population: "
                         f"{sorted(missing)[:5]} ({len(missing)} total)")

    N_h = {h: len(rows) for h, rows in strata.items()}
    reserved_by_stratum: dict[str, int] = {}
    for rid in reserved_ids:
        h = stratum_of(index[rid])
        reserved_by_stratum[h] = reserved_by_stratum.get(h, 0) + 1

    n_h = allocate(n, N_h, reserved_by_stratum)

    selected: list[dict] = []
    for h in sorted(strata):
        rows = sorted(strata[h], key=id_of)
        want = n_h[h]
        forced = [r for r in rows if id_of(r) in reserved_ids]
        rest = [r for r in rows if id_of(r) not in reserved_ids]
        if len(forced) > want:
            raise ValueError(
                f"stratum {h!r}: {len(forced)} certainty units > allocation {want}")
        rng = random.Random(f"{seed}:{h}")
        take = rng.sample(rest, want - len(forced))
        selected.extend(forced)
        selected.extend(take)

    selected.sort(key=lambda r: (stratum_of(r), id_of(r)))
    return selected, n_h, N_h


# --- stats ------------------------------------------------------------------

def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution, dependency-free.

    Regularised upper incomplete gamma Q(df/2, x/2) via the standard series /
    continued-fraction split (Numerical Recipes gammq). scipy is present in this
    env for the ML stack, but a benchmark builder should not need it to emit a
    manifest, and an ImportError two hours into a build is a bad trade for ~40
    lines.
    """
    if df <= 0:
        raise ValueError("df must be positive")
    a, x2 = df / 2.0, x / 2.0
    if x2 <= 0:
        return 1.0
    if x2 < a + 1.0:
        # series for P(a,x); Q = 1 - P
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10000):
            ap += 1.0
            d *= x2 / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x2 + a * math.log(x2) - math.lgamma(a)))
    # continued fraction for Q(a,x)
    tiny = 1e-300
    b = x2 + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return min(1.0, h * math.exp(-x2 + a * math.log(x2) - math.lgamma(a)))


def representativeness(n_h: dict[str, int], N_h: dict[str, int]) -> dict:
    """Chi-square goodness-of-fit of achieved stratum shares vs population shares.

    Expected_h = n * N_h / N. df = H - 1 (no parameters estimated). Strata with
    expected < 1 are pooled into an "other" bucket so the statistic stays valid;
    that pooling is reported.
    """
    n = sum(n_h.values())
    N = sum(N_h.values())
    if n == 0 or N == 0:
        return {"applicable": False, "reason": "empty sample or population"}
    small = [h for h in N_h if n * N_h[h] / N < 1.0]
    obs, exp = {}, {}
    pooled_o = pooled_e = 0
    for h in sorted(N_h):
        e = n * N_h[h] / N
        if h in small:
            pooled_o += n_h.get(h, 0)
            pooled_e += e
        else:
            obs[h], exp[h] = n_h.get(h, 0), e
    if pooled_e > 0:
        obs["__pooled_small__"], exp["__pooled_small__"] = pooled_o, pooled_e
    stat = sum((obs[h] - exp[h]) ** 2 / exp[h] for h in obs)
    df = max(1, len(obs) - 1)
    return {
        "applicable": True,
        "statistic": round(stat, 6),
        "df": df,
        "p_value": round(chi2_sf(stat, df), 6),
        "expected_counts": {h: round(v, 4) for h, v in exp.items()},
        "pooled_small_strata": small,
        "note": ("Chi-square on the ACHIEVED allocation vs population shares; "
                 "proportional allocation makes this small by construction, so "
                 "p is an audit of rounding/spillover, not a test of the design."),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(path: Path, *, dataset: str, seed: int, target_n: int,
                   n_h: dict[str, int], N_h: dict[str, int],
                   extra: dict | None = None) -> dict:
    """Assemble and write sampling_manifest.json; returns the dict."""
    N = sum(N_h.values())
    rows = [{
        "stratum": h,
        "N_h": N_h[h],
        "n_h": n_h[h],
        "population_share": round(N_h[h] / N, 8) if N else None,
        "sample_share": round(n_h[h] / target_n, 8) if target_n else None,
        "sampling_fraction": (round(n_h[h] / N_h[h], 8) if N_h[h] else None),
    } for h in sorted(N_h)]
    manifest = {
        "dataset": dataset,
        "protocol": ("proportional stratified simple random sampling without "
                     "replacement; largest-remainder (Hamilton) allocation; "
                     "certainty units forced first; within-stratum seed = "
                     "sha(seed:stratum)"),
        "seed": seed,
        "target_n": target_n,
        "population_n": N,
        "sample_n": sum(n_h.values()),
        "strata": rows,
        "representativeness": representativeness(n_h, N_h),
    }
    if extra:
        manifest.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return manifest


if __name__ == "__main__":
    # tiny self-test: 6 strata, one binding, certainty units
    cap = {"a": 400, "b": 200, "c": 100, "d": 50, "e": 30, "f": 20}
    got = allocate(100, cap, reserved={"f": 20})
    assert sum(got.values()) == 100, got
    assert all(got[h] <= cap[h] for h in cap), got
    assert got["f"] == 20, got
    got2 = allocate(795, cap)
    assert sum(got2.values()) == 795 and all(got2[h] <= cap[h] for h in cap)
    print("[ok] allocate:", got, "| full:", got2)
    print("[ok] chi2_sf(3.84,1) =", round(chi2_sf(3.84, 1), 4), "expect ~0.050")
    print("[ok] chi2_sf(11.07,5) =", round(chi2_sf(11.07, 5), 4), "expect ~0.050")
