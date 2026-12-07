"""E6: Error analysis of FP16-to-NF4 flipped problems."""

import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CATEGORY_MAPPING = {
    "logical_error": "reasoning_logic",
    "arithmetic_error": "calculation",
    "missing_step": "copying_missing_conditions",
    "misinterpretation": "reasoning_logic",
    "formatting_error": "format_extraction",
    "repetition_error": "other",
    "truncation_error": "other",
    "ambiguous": "other",
    "other": "other"
}


def analyze(input_path, output_dir):

    df = pd.read_csv(input_path, keep_default_na=False)

    assert len(df) == 50
    assert df["problem_id"].is_unique
    assert df["fp16_correct"].eq(1).all()
    assert df["nf4_correct"].eq(0).all()

    df["proposal_error_category"] = (
        df["primary_error_type"].map(CATEGORY_MAPPING)
    )

    assert df["proposal_error_category"].notna().all()

    detailed = (
        df["primary_error_type"]
        .value_counts()
        .rename_axis("error_type")
        .reset_index(name="count")
    )

    detailed["percentage"] = (
        detailed["count"] / len(df) * 100
    )

    grouped = (
        df["proposal_error_category"]
        .value_counts()
        .rename_axis("error_category")
        .reset_index(name="count")
    )

    grouped["percentage"] = (
        grouped["count"] / len(df) * 100
    )

    judge_summary = pd.crosstab(
        df["primary_error_type"],
        df["nf4_verdict"],
        margins=True,
        margins_name="Total"
    )

    clear = df[
        df["primary_error_type"] != "ambiguous"
    ]

    wrong = clear[
        clear["mathematically_correct"] == "No"
    ]

    right = clear[
        (clear["mathematically_correct"] == "Yes") &
        (clear["formatting_failure"] == "Yes")
    ]

    detected = wrong["nf4_verdict"].eq("INCORRECT").sum()
    missed = wrong["nf4_verdict"].eq("CORRECT").sum()

    metrics = pd.DataFrame([{
        "sample_size": len(df),
        "ambiguous_cases": len(df) - len(clear),
        "unclear_mathematical_correctness": clear["mathematically_correct"].eq("Unclear").sum(),
        "mathematically_correct_non_format_cases": int(clear["mathematically_correct"].eq("Yes").sum() - len(right)),
        "mathematical_errors": len(wrong),
        "formatting_only_failures": len(right),
        "invalid_on_mathematical_errors": wrong["nf4_verdict"].eq("INVALID").sum(),
        "mathematical_errors_detected": detected,
        "mathematical_errors_missed": missed,
        "detection_rate_pct": (
            detected / len(wrong) * 100
            if len(wrong) else float("nan")
        ),
        "miss_rate_pct": (
            missed / len(wrong) * 100
            if len(wrong) else float("nan")
        ),
        "formatting_failures_correctly_accepted":
            right["nf4_verdict"].eq("CORRECT").sum(),
        "annotation_status":
            df["annotation_status"].iloc[0] if "annotation_status" in df else "Unspecified; verification pending"
    }])

    output_dir.mkdir(parents=True, exist_ok=True)

    detailed.to_csv(
        output_dir / "e6_detailed_error_summary.csv",
        index=False
    )

    grouped.to_csv(
        output_dir / "e6_proposal_error_summary.csv",
        index=False
    )

    judge_summary.to_csv(
        output_dir / "e6_judge_error_summary.csv"
    )

    metrics.to_csv(
        output_dir / "e6_detection_metrics.csv",
        index=False
    )

    print("\nDetailed error distribution:")
    print(detailed.to_string(index=False))

    print("\nProposal error categories:")
    print(grouped.to_string(index=False))

    print("\nJudge verdict distribution:")
    print(judge_summary)

    print("\nDetection metrics:")
    print(metrics.T)

    print("\nE6 preliminary analysis completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results"
    )

    args = parser.parse_args()

    analyze(args.input, args.output_dir)
