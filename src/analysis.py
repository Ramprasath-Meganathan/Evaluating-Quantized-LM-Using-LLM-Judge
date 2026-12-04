"""E1: accuracy per variant, paired tests and answer flips.

Reads results/<variant>/full_<variant>_graded.csv for fp16, int8 and nf4 and writes
e1_summary.csv, e1_pairs.csv and flipped_ids.csv to results/.

Usage:  python src/analysis.py
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out-dir", default="results")
parser.add_argument("--bootstrap", type=int, default=10000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--threshold-points", type=float, default=3.0)
args = parser.parse_args()

variants = ["fp16", "int8", "nf4"]
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

# load the three graded files into one table, one row per problem
wide = None
for v in variants:
    path = Path(args.results_dir) / v / f"full_{v}_graded.csv"
    df = pd.read_csv(
        path,
        usecols=["problem_id", "correct", "has_answer", "truncated", "reasoning_step_count"],
    )
    df = df.drop_duplicates("problem_id", keep="last").set_index("problem_id").sort_index()

    if wide is None:
        wide = df[["reasoning_step_count"]].copy()
    elif not df.index.equals(wide.index):
        raise ValueError(f"{v} does not have the same problem_ids as fp16")

    wide[f"correct_{v}"] = df["correct"].astype(int)
    wide[f"has_answer_{v}"] = df["has_answer"].astype(int)
    wide[f"truncated_{v}"] = df["truncated"].astype(int)

n = len(wide)
print("Problems:", n)

# accuracy with Wilson intervals
rows = []
for v in variants:
    k = int(wide[f"correct_{v}"].sum())
    low, high = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    rows.append({
        "variant": v,
        "n": n,
        "correct": k,
        "accuracy_pct": 100 * k / n,
        "wilson_low_pct": 100 * low,
        "wilson_high_pct": 100 * high,
    })
summary = pd.DataFrame(rows)

# bootstrap: the same resampled problems are used for every pair
rng = np.random.default_rng(args.seed)
idx = rng.integers(0, n, size=(args.bootstrap, n), dtype=np.int32)
boot = {v: wide[f"correct_{v}"].to_numpy()[idx].mean(axis=1) for v in variants}

# paired comparison of each pair of variants
rows = []
for a, b in combinations(variants, 2):
    ca = wide[f"correct_{a}"].to_numpy()
    cb = wide[f"correct_{b}"].to_numpy()

    a_only = int(((ca == 1) & (cb == 0)).sum())  # a right, b wrong
    b_only = int(((ca == 0) & (cb == 1)).sum())  # a wrong, b right

    # exact McNemar test: only the problems where the two disagree count
    if a_only + b_only == 0:
        p = 1.0
    else:
        p = binomtest(a_only, a_only + b_only, 0.5).pvalue

    drop = 100 * (ca.mean() - cb.mean())  # positive means b is worse than a
    assert abs(drop - 100 * (a_only - b_only) / n) < 1e-9

    low, high = np.percentile(100 * (boot[a] - boot[b]), [2.5, 97.5])

    rows.append({
        "reference": a,
        "compared": b,
        "n": n,
        "a_right_b_wrong": a_only,
        "a_wrong_b_right": b_only,
        "discordant": a_only + b_only,
        "drop_points": drop,
        "boot_ci_low": low,
        "boot_ci_high": high,
        "p_mcnemar": p,
    })
pairs = pd.DataFrame(rows)

# Holm correction over the three p-values
p_raw = pairs["p_mcnemar"].to_numpy()
order = np.argsort(p_raw)
p_holm = np.zeros(len(p_raw))
largest = 0.0
for rank, i in enumerate(order):
    largest = max(largest, min(1.0, (len(p_raw) - rank) * p_raw[i]))
    p_holm[i] = largest
pairs["p_holm"] = p_holm

pairs["significant_holm_0.05"] = pairs["p_holm"] < 0.05
big_enough = pairs["drop_points"] >= args.threshold_points
pairs[f"drop_ge_{args.threshold_points:g}_points"] = big_enough
pairs["meets_rule"] = pairs["significant_holm_0.05"] & big_enough

# problems fp16 solved that a quantized variant got wrong
lost_int8 = (wide["correct_fp16"] == 1) & (wide["correct_int8"] == 0)
lost_nf4 = (wide["correct_fp16"] == 1) & (wide["correct_nf4"] == 0)
flipped = wide[lost_int8 | lost_nf4].copy()
flipped.insert(0, "lost_in_int8", lost_int8[flipped.index].astype(int))
flipped.insert(1, "lost_in_nf4", lost_nf4[flipped.index].astype(int))
flipped = flipped.reset_index()

summary.to_csv(out_dir / "e1_summary.csv", index=False)
pairs.to_csv(out_dir / "e1_pairs.csv", index=False)
flipped.to_csv(out_dir / "flipped_ids.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
print()
print(summary.round(2).to_string(index=False))
print()
print(pairs.round(4).to_string(index=False))
print()
print("Flipped (fp16 right, quantized wrong):", len(flipped))
print("  lost in int8:", int(flipped["lost_in_int8"].sum()))
print("  lost in nf4 :", int(flipped["lost_in_nf4"].sum()))
print("Saved to", out_dir)
