import re

FINAL_ANSWER = re.compile(
    r"final answer[\s*:]*(?:is[\s*:]*)?[<\s]*(?:\\boxed\{)?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)

def extract_answer(response):
    """Return the number after the last 'Final answer', or None if absent."""
    matches = FINAL_ANSWER.findall(response)

    if not matches:
        return None

    return float(matches[-1].replace(",", ""))

if __name__ == "__main__":
    test_cases = [
        ("Final answer: 18", 18),
        ("Final answer: 18.", 18),
        ("Final answer: $1,200", 1200),
        ("**Final answer:** 18", 18),
        ("**Final answer**: 18", 18),
        ("**Final answer: 18**", 18),
        ("Final answer: 18 eggs", 18),
        ("Final answer: \\boxed{18}", 18),
        ("Final answer: -5", -5),
        ("Final answer: 7.50", 7.5),
        ("Final answer is 42.", 42),
        ("FINAL ANSWER: 9", 9),
        ("Final answer: 5\n...\nFinal answer: 8", 8),
        ("Final answer: <number>", None),
        ("The total is 18 eggs.", None),
        ("Step 1: 5 + 3 = 8. Then we mu", None),
        ("", None),
    ]

    failed_count = 0

    for sample_text, expected_answer in test_cases:
        extracted_answer = extract_answer(sample_text)
        is_match = extracted_answer == expected_answer

        if not is_match:
            failed_count += 1

        status = "OK  " if is_match else "FAIL"
        print(f"{status} {sample_text!r} -> {extracted_answer} (expected {expected_answer})")

    print("\nAll passed" if failed_count == 0 else f"\n{failed_count} FAILED")
