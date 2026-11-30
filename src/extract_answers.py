import re

# "Final answer" followed by a number. Allowed in between: ":", bold (**), "is",
# "<", "$" and "\boxed{". "-" is not allowed there, so a minus stays part of the
# number. Anything after the number (period, unit, closing **) is not captured.

FINAL_ANSWER = re.compile(
    r"final answer[\s*:]*(?:is[\s*:]*)?[<\s]*(?:\\boxed\{)?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)

def extract_answer(response):
        """Return the number after the last 'Final answer', or None if absent."""
        matches = FINAL_ANSWER.findall(response)
        if not matches:
            return None
        # remove commas and convert to float
        return float(matches[-1].replace(",", ""))

if __name__ == "__main__":
    cases = [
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
        ("Therefore, the total is 104 hours.", None),
        ("Final answer: Josh made a profit of $50,000.", None),
        ("The total is 18 eggs.", None),
        ("", None),
    ]

    failed = 0
    for text, expected in cases:
        got = extract_answer(text)
        ok = got == expected
        failed += not ok
        print("OK  " if ok else "FAIL", repr(text), "->", got)

    print("\nAll passed" if failed == 0 else f"\n{failed} FAILED")