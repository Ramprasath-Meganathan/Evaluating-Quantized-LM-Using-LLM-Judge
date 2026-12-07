import argparse
import os
import pandas as pd
from pathlib import Path
from judge import ROOT, load_records, read_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    all_records = load_records()
    rows = read_checkpoint(args.input, all_records)
    if len(rows) != len(all_records):
        raise ValueError("Incomplete checkpoint")
    full_judge_df = pd.DataFrame(rows.values())
    os.chdir(ROOT)
    judge_summary = pd.crosstab(
        full_judge_df["precision"],
        full_judge_df["verdict"]
    ).reindex(
        index=["fp16", "int8", "nf4"],
        columns=["CORRECT", "INCORRECT", "INVALID"],
        fill_value=0
    )

    judge_summary["Total"] = judge_summary.sum(axis=1)

    judge_summary["Judge-Estimated Accuracy (%)"] = (
        judge_summary["CORRECT"] /
        judge_summary["Total"] * 100
    ).round(2)


    from sklearn.metrics import confusion_matrix, cohen_kappa_score

    comparison_results = []
    merged_results = []

    for variant in ["fp16", "int8", "nf4"]:

        path = Path(
            f"results/{variant}/full_{variant}_graded.csv"
        )

        graded = pd.read_csv(path)

        judge = full_judge_df[
            full_judge_df["precision"] == variant
        ]

        merged = graded.merge(
            judge,
            on=["problem_id", "precision"],
            validate="one_to_one"
        )

        assert len(merged) == 1319

        # Verify that grading refers to the same responses
        original = {
            r["problem_id"]: r["response"]
            for r in all_records
            if r["precision"] == variant
        }

        assert all(
            row.response == original[row.problem_id]
            for row in merged.itertuples()
        )

        valid = merged[
            merged["verdict"].isin(["CORRECT", "INCORRECT"])
        ].copy()

        y_true = valid["correct"].astype(int)
        y_pred = (valid["verdict"] == "CORRECT").astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        actual_accuracy = merged["correct"].mean() * 100

        judge_accuracy = (
            merged["verdict"] == "CORRECT"
        ).mean() * 100

        comparison_results.append({
            "precision": variant,
            "total": len(merged),
            "actual_accuracy_pct": actual_accuracy,
            "judge_accuracy_pct": judge_accuracy,
            "overestimation_pp": judge_accuracy - actual_accuracy,
            "agreement_pct": (y_true == y_pred).mean() * 100,
            "cohen_kappa": cohen_kappa_score(y_true, y_pred),
            "sensitivity_pct": tp / (tp + fn) * 100,
            "specificity_pct": tn / (tn + fp) * 100,
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "invalid": len(merged) - len(valid)
        })

        merged_results.append(merged)

    e5_comparison = pd.DataFrame(comparison_results)

    e5_merged = pd.concat(
        merged_results, ignore_index=True
    )

    print(e5_comparison.round(4).to_string(index=False))

    paired = e5_merged.pivot(
        index="problem_id",
        columns="precision",
        values=["correct", "verdict"]
    )

    assert len(paired) == 1319

    # Problems FP16 solved correctly but NF4 got wrong
    flipped = paired[
        (paired["correct"]["fp16"] == 1) &
        (paired["correct"]["nf4"] == 0)
    ]

    detected = (
        flipped["verdict"]["nf4"] == "INCORRECT"
    ).sum()

    detection_rate = detected / len(flipped) * 100

    actual = e5_comparison.set_index(
        "precision"
    )["actual_accuracy_pct"]

    judge = e5_comparison.set_index(
        "precision"
    )["judge_accuracy_pct"]

    actual_gap = actual["fp16"] - actual["nf4"]
    judge_gap = judge["fp16"] - judge["nf4"]

    gap_error = judge_gap - actual_gap

    e5_degradation = pd.DataFrame([{
        "actual_gap_pp": actual_gap,
        "judge_gap_pp": judge_gap,
        "signed_gap_error_pp": gap_error,
        "absolute_gap_error_pp": abs(gap_error),
        "flipped_problems": len(flipped),
        "detected_problems": detected,
        "invalid_on_flipped": (
            flipped["verdict"]["nf4"] == "INVALID"
        ).sum(),
        "detection_rate_pct": detection_rate,
        "gap_error_below_2pp": abs(gap_error) < 2,
        "detection_at_least_70pct": detection_rate >= 70
    }])

    print(e5_degradation.round(4).to_string(index=False))

    e5_degradation.to_csv(
        "results/e5_degradation.csv",
        index=False
    )

    full_judge_df.to_csv("results/full_judge_results.csv", index=False)
    judge_summary.to_csv("results/e5_judge_summary.csv")
    e5_comparison.to_csv("results/e5_comparison.csv", index=False)
    e5_merged.to_csv("results/e5_merged_results.csv", index=False)
    for name, count in [("full_judge_results",3957),("e5_judge_summary",3),("e5_comparison",3),("e5_merged_results",3957),("e5_degradation",1)]:
        if len(pd.read_csv(f"results/{name}.csv")) != count:
            raise ValueError(f"Export verification failed: {name}")
    print("All five E5 exports verified")

if __name__ == "__main__":
    main()
