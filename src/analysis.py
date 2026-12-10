"""E1 and E2: accuracy per variant, paired tests, answer flips, and accuracy by reasoning steps.

Reads results/<variant>/full_<variant>_graded.csv for fp16, int8 and nf4 and writes
e1_summary.csv, e1_pairs.csv, flipped_ids.csv, e2_by_steps.csv and e2_trend.csv to results/.
It also writes e2_group_bootstrap.csv, e2_trend_covariates.csv and e3_median.csv
(the last one from the e3_*_raw.csv timing files).

Usage:  python src/analysis.py
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

def fit_logit(x, y):
    # logistic regression with an intercept, Newton's method (x can have one or more columns)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        mu = 1 / (1 + np.exp(-X @ beta))
        w = mu * (1 - mu)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - mu))
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    mu = 1 / (1 + np.exp(-X @ beta))
    w = mu * (1 - mu)
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    return beta, cov


parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", default="results")
parser.add_argument("--out-dir", default="results")
parser.add_argument("--data", default="data/gsm8k_clean.jsonl")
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

# E2: accuracy by number of reasoning steps (groups 2, 3, 4, 5+)
steps = wide["reasoning_step_count"].clip(2, 5)
print("problems with fewer than 2 steps:", int((wide["reasoning_step_count"] < 2).sum()))

rows = []
for g, label in [(2, "2"), (3, "3"), (4, "4"), (5, "5+")]:
    sub = wide[steps == g]
    for v in variants:
        k = int(sub[f"correct_{v}"].sum())
        low, high = binomtest(k, len(sub)).proportion_ci(method="wilson")
        rows.append({
            "steps": label,
            "variant": v,
            "n": len(sub),
            "correct": k,
            "accuracy_pct": 100 * k / len(sub),
            "wilson_low_pct": 100 * low,
            "wilson_high_pct": 100 * high,
        })
by_steps = pd.DataFrame(rows)

# drop compared with fp16 in the same group
base = by_steps[by_steps["variant"] == "fp16"].set_index("steps")["accuracy_pct"]
by_steps["drop_vs_fp16_points"] = by_steps["steps"].map(base) - by_steps["accuracy_pct"]

# among the problems fp16 solved, does nf4 fail more often as the step count goes up?
solved = wide[wide["correct_fp16"] == 1]
x = steps[solved.index].to_numpy().astype(float)
y = (solved["correct_nf4"] == 0).to_numpy().astype(float)
beta, cov = fit_logit(x, y)
se = np.sqrt(cov[1, 1])
trend = pd.DataFrame([{
    "variant": "nf4",
    "problems_fp16_solved": len(solved),
    "nf4_lost": int(y.sum()),
    "slope_log_odds_per_step": beta[1],
    "odds_ratio_per_step": np.exp(beta[1]),
    "or_ci_low": np.exp(beta[1] - 1.96 * se),
    "or_ci_high": np.exp(beta[1] + 1.96 * se),
    "p_value": 2 * norm.sf(abs(beta[1] / se)),
}])

summary.to_csv(out_dir / "e1_summary.csv", index=False)
pairs.to_csv(out_dir / "e1_pairs.csv", index=False)
flipped.to_csv(out_dir / "flipped_ids.csv", index=False)
by_steps.to_csv(out_dir / "e2_by_steps.csv", index=False)
trend.to_csv(out_dir / "e2_trend.csv", index=False)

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
print()
print(by_steps.round(2).to_string(index=False))
print()
print(trend.round(4).to_string(index=False))
print("Saved to", out_dir)

# ---------------------------------------------------------------------------
# Extra statistics from the proposal (added later, the outputs above are unchanged)
# ---------------------------------------------------------------------------

# E2: paired bootstrap CI of the drop inside each step group
rng_groups = np.random.default_rng(args.seed)
rows = []
for g, label in [(2, "2"), (3, "3"), (4, "4"), (5, "5+")]:
    sub = wide[steps == g]
    m = len(sub)
    gidx = rng_groups.integers(0, m, size=(args.bootstrap, m), dtype=np.int32)
    base = sub["correct_fp16"].to_numpy()
    for v in ["int8", "nf4"]:
        comp = sub[f"correct_{v}"].to_numpy()
        diff = 100 * (base[gidx].mean(axis=1) - comp[gidx].mean(axis=1))
        low, high = np.percentile(diff, [2.5, 97.5])
        a_only = int(((base == 1) & (comp == 0)).sum())
        b_only = int(((base == 0) & (comp == 1)).sum())
        p = 1.0 if a_only + b_only == 0 else binomtest(a_only, a_only + b_only, 0.5).pvalue
        rows.append({
            "steps": label,
            "compared": v,
            "n": m,
            "drop_points": 100 * (base.mean() - comp.mean()),
            "boot_ci_low": low,
            "boot_ci_high": high,
            "fp16_right_only": a_only,
            "compared_right_only": b_only,
            "p_mcnemar": p,
        })
group_boot = pd.DataFrame(rows)

# E2 robustness check: same regression as above plus problem-level covariates
questions = pd.read_json(args.data, lines=True).set_index("problem_id").loc[wide.index]
q = questions["question"].astype(str)
covariates = pd.DataFrame({
    "steps": steps.astype(float),
    "question_words": q.str.split().str.len().astype(float),
    "numbers_in_question": q.str.replace(",", "").str.count(r"\d+(?:\.\d+)?").astype(float),
    "log10_abs_answer": np.log10(questions["reference_answer"].astype(float).abs() + 1),
}, index=wide.index).loc[solved.index]

# standardize everything except steps, so those odds ratios are per 1 SD
for c in ["question_words", "numbers_in_question", "log10_abs_answer"]:
    covariates[c] = (covariates[c] - covariates[c].mean()) / covariates[c].std()

beta, cov = fit_logit(covariates.to_numpy(), y)
rows = []
for i, name in enumerate(covariates.columns, start=1):
    se = np.sqrt(cov[i, i])
    rows.append({
        "term": name,
        "unit": "per step" if name == "steps" else "per 1 SD",
        "odds_ratio": np.exp(beta[i]),
        "or_ci_low": np.exp(beta[i] - 1.96 * se),
        "or_ci_high": np.exp(beta[i] + 1.96 * se),
        "p_value": 2 * norm.sf(abs(beta[i] / se)),
    })
trend_cov = pd.DataFrame(rows)
corr = covariates["steps"].corr(covariates["question_words"], method="spearman")

# E3: median and spread from the raw timing repeats
rows = []
for v in variants:
    raw_path = Path(args.results_dir) / f"e3_{v}_raw.csv"
    if not raw_path.exists():
        continue
    raw = pd.read_csv(raw_path)
    for bs, grp in raw.groupby("batch_size"):
        rows.append({
            "precision": v,
            "batch_size": bs,
            "repeats": len(grp),
            "latency_median_s": grp["latency_s"].median(),
            "latency_min_s": grp["latency_s"].min(),
            "latency_max_s": grp["latency_s"].max(),
            "tokens_per_s_median": grp["tokens_per_s"].median(),
            "tokens_per_s_min": grp["tokens_per_s"].min(),
            "tokens_per_s_max": grp["tokens_per_s"].max(),
        })
e3_median = pd.DataFrame(rows)

group_boot.to_csv(out_dir / "e2_group_bootstrap.csv", index=False)
trend_cov.to_csv(out_dir / "e2_trend_covariates.csv", index=False)
e3_median.to_csv(out_dir / "e3_median.csv", index=False)

print()
print(group_boot.round(3).to_string(index=False))
print()
print(trend_cov.round(4).to_string(index=False))
print(f"Spearman correlation of steps and question length (FP16-solved problems): {corr:.2f}")
print()
print(e3_median.round(3).to_string(index=False))
