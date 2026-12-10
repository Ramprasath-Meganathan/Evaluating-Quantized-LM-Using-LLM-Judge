"""Judge comparison metrics (Phi, GPT-OSS and the two combined judges).

A verdict that is not CORRECT or INCORRECT (INVALID, NEEDS_REVIEW) is left out of
agreement, sensitivity, specificity and kappa, and counted as unresolved instead.
"""

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

VALID = ["CORRECT", "INCORRECT"]
KEYS = ["problem_id", "precision", "response_hash"]


def pct(a, b):
    return 100 * a / b if b else float("nan")


def consensus(p, g):
    # only give a verdict when Phi and GPT-OSS agree
    if p == g and p in VALID:
        return p
    return "NEEDS_REVIEW"


def cascade(p, g):
    # trust Phi when it rejects, otherwise ask GPT-OSS
    if p == "INCORRECT":
        return "INCORRECT"
    if g in VALID:
        return g
    return "NEEDS_REVIEW"


def add_hybrids(d):
    d = d.copy()
    d["hybrid_consensus"] = [consensus(p, g) for p, g in zip(d.phi, d.gpt_oss)]
    d["hybrid_cascade"] = [cascade(p, g) for p, g in zip(d.phi, d.gpt_oss)]
    return d


def metrics(d, judges):
    """One row per judge column in d, compared against d.correct (exact match)."""
    rows = []
    for j in judges:
        v = d[d[j].isin(VALID)]
        y = v.correct.astype(int)
        pred = v[j].eq("CORRECT").astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

        if len(v) and len(set(y) | set(pred)) > 1:
            kappa = cohen_kappa_score(y, pred)
        else:
            kappa = float("nan")

        unresolved = ~d[j].isin(VALID)
        rows.append(dict(
            judge=j,
            total=len(d),
            valid=len(v),
            unresolved=len(d) - len(v),
            coverage_pct=pct(len(v), len(d)),
            agreement_pct=pct(tp + tn, len(v)),
            sensitivity_pct=pct(tp, tp + fn),
            specificity_pct=pct(tn, tn + fp),
            kappa=kappa,
            true_positives=tp,
            true_negatives=tn,
            false_positives=fp,
            false_negatives=fn,
            correct_classification_all_pct=pct(tp + tn, len(d)),
            false_acceptance_all_negatives_pct=pct(fp, d.correct.eq(0).sum()),
            unresolved_correct=int((d.correct.eq(1) & unresolved).sum()),
            unresolved_incorrect=int((d.correct.eq(0) & unresolved).sum()),
        ))
    return pd.DataFrame(rows)


def full_metrics(d, judges):
    """Per-variant metrics and the E5 degradation check, only for the full 3,957 responses."""
    assert len(d) == 3957 and not d.duplicated(["problem_id", "precision"]).any()
    rows = []
    gaps = []
    for j in judges:
        grouped = []
        for p in ["fp16", "int8", "nf4"]:
            v = d[d.precision.eq(p)]
            assert len(v) == 1319
            r = metrics(v, [j]).iloc[0].to_dict()
            r["precision"] = p
            r["actual_accuracy_pct"] = 100 * v.correct.mean()
            r["judge_estimated_accuracy_pct"] = 100 * v[j].eq("CORRECT").mean()
            # accuracy if every unresolved verdict turned out CORRECT
            r["unresolved_upper_accuracy_pct"] = 100 * (v[j].eq("CORRECT") | ~v[j].isin(VALID)).mean()
            grouped.append(r)
            rows.append(r)

        s = pd.DataFrame(grouped).set_index("precision")

        # flipped = FP16 right, NF4 wrong
        pv = d.pivot(index="problem_id", columns="precision", values=["correct", j])
        f = pv[(pv["correct"]["fp16"] == 1) & (pv["correct"]["nf4"] == 0)]

        gap = s.loc["fp16", "actual_accuracy_pct"] - s.loc["nf4", "actual_accuracy_pct"]
        est = s.loc["fp16", "judge_estimated_accuracy_pct"] - s.loc["nf4", "judge_estimated_accuracy_pct"]
        detected = int(f[j]["nf4"].eq("INCORRECT").sum())
        unresolved = int((~f[j]["nf4"].isin(VALID)).sum())

        gaps.append(dict(
            judge=j,
            actual_gap_pp=gap,
            judge_gap_pp=est,
            absolute_gap_error_pp=abs(est - gap),
            flipped_problems=len(f),
            detected_problems=detected,
            unresolved_flipped=unresolved,
            detection_rate_pct=pct(detected, len(f)),
            gap_error_below_2pp=abs(est - gap) < 2,
            detection_at_least_70pct=pct(detected, len(f)) >= 70,
        ))
    return pd.DataFrame(rows), pd.DataFrame(gaps)
