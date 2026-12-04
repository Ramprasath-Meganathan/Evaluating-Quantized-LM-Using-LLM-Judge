"""E1: accuracy per variant, paired tests, and answer flips.

Reads the three graded CSVs written by src/grading.py:
    results/<variant>/full_<variant>_graded.csv   (variant: fp16, int8, nf4)

Writes:
    results/e1_summary.csv   accuracy and Wilson 95% CI per variant
    results/e1_pairs.csv     paired comparison for each pair of variants
    results/flipped_ids.csv  problems FP16 got right that a quantized variant got wrong

Usage:
    python src/analysis.py
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

VARIANTS = ["fp16", "int8", "nf4"]
COLUMNS = ["problem_id", "correct", "has_answer", "truncated", "reasoning_step_count"]


def load_variant(results_dir, variant):
    path = Path(results_dir) / variant / f"full_{variant}_graded.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing graded file: {path}")
    df = pd.read_csv(path, usecols=COLUMNS)
    df = df.drop_duplicates("problem_id", keep="last").set_index("problem_id")
    for col in ("correct", "has_answer", "truncated"):
        df[col] = df[col].astype(int)
    return df.sort_index()


def load_all(results_dir):
    tables = {v: load_variant(results_dir, v) for v in VARIANTS}
    ids = tables["fp16"].index
    for v in VARIANTS:
        if not tables[v].index.equals(ids):
            raise ValueError(f"{v} does not cover the same problem_ids as fp16")
    wide = pd.DataFrame(index=ids)
    wide["reasoning_step_count"] = tables["fp16"]["reasoning_step_count"]
    for v in VARIANTS:
        wide[f"correct_{v}"] = tables[v]["correct"]
        wide[f"has_answer_{v}"] = tables[v]["has_answer"]
        wide[f"truncated_{v}"] = tables[v]["truncated"]
    return wide


def accuracy_table(wide):
    rows = []
    n = len(wide)
    for v in VARIANTS:
        k = int(wide[f"correct_{v}"].sum())
        lo, hi = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        rows.append({
            "variant": v, "n": n, "correct": k,
            "accuracy_pct": 100 * k / n,
            "wilson_low_pct": 100 * lo, "wilson_high_pct": 100 * hi,
        })
    return pd.DataFrame(rows)


def holm(p_values):
    """Holm step-down adjustment. Returns adjusted p-values in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def pair_table(wide, n_boot, seed, threshold_points):
    n = len(wide)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n), dtype=np.int32)  # shared by every pair
    boot_means = {v: wide[f"correct_{v}"].to_numpy()[idx].mean(axis=1) for v in VARIANTS}

    rows = []
    for a, b_var in combinations(VARIANTS, 2):
        ca = wide[f"correct_{a}"].to_numpy()
        cb = wide[f"correct_{b_var}"].to_numpy()
        b = int(((ca == 1) & (cb == 0)).sum())  # A right, B wrong
        c = int(((ca == 0) & (cb == 1)).sum())  # A wrong, B right
        p_raw = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue

        diff_points = 100 * (ca.mean() - cb.mean())  # positive: B is worse than A
        assert abs(diff_points - 100 * (b - c) / n) < 1e-9, "paired counts do not match the accuracy difference"

        boot_diff = 100 * (boot_means[a] - boot_means[b_var])
        lo, hi = np.percentile(boot_diff, [2.5, 97.5])
        rows.append({
            "reference": a, "compared": b_var, "n": n,
            "a_right_b_wrong": b, "a_wrong_b_right": c, "discordant": b + c,
            "drop_points": diff_points,
            "boot_ci_low": lo, "boot_ci_high": hi,
            "p_mcnemar": p_raw,
        })
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_mcnemar"].to_numpy())
    out["significant_holm_0.05"] = out["p_holm"] < 0.05
    out[f"drop_ge_{threshold_points:g}_points"] = out["drop_points"] >= threshold_points
    out["meets_rule"] = out["significant_holm_0.05"] & out[f"drop_ge_{threshold_points:g}_points"]
    return out


def flipped_table(wide):
    lost_int8 = (wide["correct_fp16"] == 1) & (wide["correct_int8"] == 0)
    lost_nf4 = (wide["correct_fp16"] == 1) & (wide["correct_nf4"] == 0)
    flipped = wide[lost_int8 | lost_nf4].copy()
    flipped.insert(0, "lost_in_int8", lost_int8[flipped.index].astype(int))
    flipped.insert(1, "lost_in_nf4", lost_nf4[flipped.index].astype(int))
    return flipped.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold-points", type=float, default=3.0,
                        help="practical accuracy drop (percentage points) from the decision rules")
    args = parser.parse_args()

    wide = load_all(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = accuracy_table(wide)
    pairs = pair_table(wide, args.bootstrap, args.seed, args.threshold_points)
    flipped = flipped_table(wide)

    summary.to_csv(out_dir / "e1_summary.csv", index=False)
    pairs.to_csv(out_dir / "e1_pairs.csv", index=False)
    flipped.to_csv(out_dir / "flipped_ids.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print(f"\nProblems: {len(wide)}\n")
    print(summary.round(2).to_string(index=False))
    print()
    print(pairs.round(4).to_string(index=False))
    print(f"\nFlipped problems (FP16 right, a quantized variant wrong): {len(flipped)}")
    print(f"  lost in int8: {int(flipped['lost_in_int8'].sum())}")
    print(f"  lost in nf4 : {int(flipped['lost_in_nf4'].sum())}")
    print(f"\nWrote e1_summary.csv, e1_pairs.csv, flipped_ids.csv to {out_dir}/")


if __name__ == "__main__":
    main()
