import argparse
import json

import pandas as pd

from extract_answers import extract_answer

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def is_correct(prediction, reference):
    if prediction is None or reference is None:
        return 0
    return int(abs(prediction - reference) < 1e-6)

def grade_file(results_path, reference_path):
    results = pd.DataFrame(load_jsonl(results_path))
    reference = pd.DataFrame(load_jsonl(reference_path))

    # keep the newest row if a problem was generated more than once
    results = results.drop_duplicates("problem_id", keep="last")

    reference["reference"] = reference["reference_answer"].apply(
        lambda x: float(x) if x not in (None, "") else None
    )

    df = results.merge(
        reference[["problem_id", "reference", "reasoning_step_count"]],
        on="problem_id",
        how="left",
    )

    df["prediction"] = df["response"].apply(extract_answer)
    df["has_answer"] = df["prediction"].notna()
    df["correct"] = [
        is_correct(p, r) for p, r in zip(df["prediction"], df["reference"])
    ]

    keep = [
        "problem_id", "precision", "prediction", "reference", "correct",
        "has_answer", "truncated", "output_tokens", "reasoning_step_count",
        "response",
    ]
    return df[[c for c in keep if c in df.columns]]


def summarize(df):
    print(f"problems graded : {len(df)}")
    print(f"accuracy        : {df['correct'].mean():.3f}")
    print(f"no final answer : {(~df['has_answer']).mean():.3f}")
    if "truncated" in df.columns:
        print(f"truncated       : {df['truncated'].mean():.3f}")
    print(f"mean tokens     : {df['output_tokens'].mean():.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--reference", default="data/gsm8k_clean.jsonl")
    parser.add_argument("--out")
    parser.add_argument("--show-none", action="store_true")
    args = parser.parse_args()

    graded = grade_file(args.results, args.reference)
    summarize(graded)

    if args.show_none:
        for _, row in graded[~graded["has_answer"]].iterrows():
            print(f"\n--- problem {row['problem_id']} (no answer) ...{row['response'][-150:]!r}")

    if args.out:
        graded.to_csv(args.out, index=False)