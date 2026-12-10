import re
import pandas as pd
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["fp16", "int8", "nf4"]

FINAL_MARKER = re.compile(
    r"final answer",
    re.IGNORECASE
)


def has_repetition_loop(response, threshold=3):
    """Detect repeated substantive lines."""

    lines = [
        re.sub(r"\s+", " ", line.strip()).lower()
        for line in str(response).splitlines()
        if line.strip()
    ]

    # Exclude standalone formatting symbols
    lines = [
        line for line in lines
        if re.search(r"[a-z0-9]", line)
    ]

    counts = Counter(lines)

    return any(
        count >= threshold
        for count in counts.values()
    )


def classify_no_answer(response):
    """Categorize failed answer extractions."""

    response = str(response)
    markers = list(FINAL_MARKER.finditer(response))

    if not markers:
        return "no_final_line"

    suffix = response[markers[-1].end():]

    suffix = re.sub(
        r"^[\s*:]+",
        "",
        suffix
    )

    suffix = re.sub(
        r"^is\b[\s*:]*",
        "",
        suffix,
        flags=re.IGNORECASE
    )

    if re.match(r"[A-Za-z]", suffix):
        return "final_answer_with_words"

    return "other_final_format"


def analyze_variant(variant):

    path = (
        ROOT / "results" / variant /
        f"full_{variant}_graded.csv"
    )

    df = pd.read_csv(path)

    assert len(df) == 1319
    assert df["problem_id"].is_unique
    assert df["precision"].eq(variant).all()

    total = len(df)

    answered = df[df["has_answer"] == True]

    failed = df[df["has_answer"] == False].copy()

    assert len(answered) + len(failed) == total

    failed["failure_type"] = failed["response"].apply(
        classify_no_answer
    )

    words = (
        failed["failure_type"] ==
        "final_answer_with_words"
    ).sum()

    no_final = (
        failed["failure_type"] ==
        "no_final_line"
    ).sum()

    other_format = (
        failed["failure_type"] ==
        "other_final_format"
    ).sum()

    assert words + no_final + other_format == len(failed)

    repetition = df["response"].apply(
        has_repetition_loop
    )

    return {
        "precision": variant,
        "total_problems": total,

        "answered_count": len(answered),
        "no_answer_count": len(failed),
        "no_answer_rate_pct": len(failed) / total * 100,

        "final_answer_with_words_count": words,
        "final_answer_with_words_rate_pct": words / total * 100,

        "no_final_line_count": no_final,
        "no_final_line_rate_pct": no_final / total * 100,

        "other_final_format_count": other_format,
        "other_final_format_rate_pct": other_format / total * 100,

        "final_marker_failure_count": words + other_format,
        "final_marker_failure_rate_pct":
            (words + other_format) / total * 100,

        "overall_accuracy_pct":
            df["correct"].mean() * 100,

        "accuracy_among_answered_pct":
            answered["correct"].mean() * 100,

        "truncated_count": int(df["truncated"].sum()),
        "truncation_rate_pct":
            df["truncated"].mean() * 100,

        "repetition_loop_count": int(repetition.sum()),
        "repetition_loop_rate_pct":
            repetition.mean() * 100,

        "mean_output_tokens":
            df["output_tokens"].mean(),

        "median_output_tokens":
            df["output_tokens"].median()
    }


def main():

    assert classify_no_answer("**Final answer:** John has 18 apples") == "final_answer_with_words"
    assert classify_no_answer("Final answer: \\frac{1}{2}") == "other_final_format"
    assert classify_no_answer("The answer is 18") == "no_final_line"
    results = [
        analyze_variant(variant)
        for variant in VARIANTS
    ]

    summary = pd.DataFrame(results)

    output_path = ROOT / "results" / "e4_behavior.csv"

    summary.to_csv(output_path, index=False)

    print(summary.round(4).to_string(index=False))

    print("\nE4 analysis completed.")
    print("Saved to:", output_path)

    # Wilson 95% intervals for the rates above (added later, e4_behavior.csv is unchanged)
    from scipy.stats import binomtest

    ci_rows = []
    for _, row in summary.iterrows():
        rates = [
            ("no_parsable_answer", row["no_answer_count"], row["total_problems"]),
            ("final_answer_with_words", row["final_answer_with_words_count"], row["total_problems"]),
            ("no_final_line", row["no_final_line_count"], row["total_problems"]),
            ("truncated", row["truncated_count"], row["total_problems"]),
            ("repetition_loop", row["repetition_loop_count"], row["total_problems"]),
            ("accuracy_among_answered",
             round(row["accuracy_among_answered_pct"] * row["answered_count"] / 100),
             row["answered_count"]),
        ]
        for metric, k, n in rates:
            low, high = binomtest(int(k), int(n)).proportion_ci(method="wilson")
            ci_rows.append({
                "precision": row["precision"],
                "metric": metric,
                "count": int(k),
                "n": int(n),
                "rate_pct": 100 * k / n,
                "wilson_low_pct": 100 * low,
                "wilson_high_pct": 100 * high,
            })

    ci = pd.DataFrame(ci_rows)
    ci_path = ROOT / "results" / "e4_behavior_ci.csv"
    ci.to_csv(ci_path, index=False)
    print()
    print(ci.round(2).to_string(index=False))
    print("Saved to:", ci_path)


if __name__ == "__main__":
    main()
