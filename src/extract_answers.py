import re

FINAL_ANSWER_MARKER = re.compile(
    r"final answer[\s*:]*\s*(?:is\s*)?",
    re.IGNORECASE,
)
CONCLUSION_MARKER = re.compile(
    r"\b(?:therefore|thus|hence|in conclusion)\b",
    re.IGNORECASE,
)
BOLD_SEGMENT = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
NUMBER_COMPONENT = (
    r"[+-]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?"
)
UNSIGNED_NUMBER_COMPONENT = (
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?"
)
ANSWER_VALUE = re.compile(
    rf"(?<![\w.])\$?\s*(?:\\boxed\{{\s*)?"
    rf"(?:(?P<mixed_whole>{NUMBER_COMPONENT})\s+"
    rf"(?P<mixed_numerator>{UNSIGNED_NUMBER_COMPONENT})\s*/\s*"
    rf"(?P<mixed_denominator>{UNSIGNED_NUMBER_COMPONENT})"
    rf"|\\(?:d?frac)\s*\{{(?P<latex_numerator>{NUMBER_COMPONENT})\}}\s*"
    rf"\{{(?P<latex_denominator>{NUMBER_COMPONENT})\}}"
    rf"|(?P<numerator>{NUMBER_COMPONENT})\s*/\s*(?P<denominator>{NUMBER_COMPONENT})"
    rf"|(?P<number>{NUMBER_COMPONENT}))"
    rf"(?:\s*\}})?"
)
ANSWER_CUE = re.compile(
    r"\b(?:answer|result|total|sum|difference|profit|revenue|cost|price|"
    r"amount|distance|number|value|speed|pension|age)\b.{0,100}?"
    r"\b(?:is|was|are|equals?|equal to|comes to|will be|would be|:)\s*$",
    re.IGNORECASE | re.DOTALL,
)
PROFIT_OF_CUE = re.compile(r"\bprofit\s+of\s*$", re.IGNORECASE)
MONEY_ACTION_CUE = re.compile(
    r"\b(?:spend|spends|spent|cost|costs|earn|earned|make|makes|made|save|saves|"
    r"pay|pays)\s*$",
    re.IGNORECASE,
)
ANSWER_UNIT_SUFFIX = re.compile(
    r"\s*(?:dozens?|pieces?|hours?|seconds?|liters?\s+of\s+water)\b",
    re.IGNORECASE,
)
ANSWER_UNIT_ACTION_CUE = re.compile(
    r"\b(?:eat|eats|contain|contains|obtained|spend|spends|spent|take|takes|"
    r"run|runs)\b.{0,40}$|\bin\s*$",
    re.IGNORECASE | re.DOTALL,
)


def parse_value(match):
    def as_float(value):
        return float(value.replace(",", ""))

    if match.group("mixed_whole") is not None:
        whole = as_float(match.group("mixed_whole"))
        numerator = as_float(match.group("mixed_numerator"))
        denominator = as_float(match.group("mixed_denominator"))
        if denominator == 0:
            return None
        sign = -1 if whole < 0 else 1
        return whole + sign * numerator / denominator

    if match.group("latex_numerator") is not None:
        numerator = as_float(match.group("latex_numerator"))
        denominator = as_float(match.group("latex_denominator"))
        if denominator == 0:
            return None
        return numerator / denominator

    if match.group("numerator") is not None:
        numerator = as_float(match.group("numerator"))
        denominator = as_float(match.group("denominator"))
        if denominator == 0:
            return None
        return numerator / denominator

    return as_float(match.group("number"))


def extract_answer(response):
    """Extract an unambiguous numeric value from the answer or conclusion."""
    response = response.replace("\N{MINUS SIGN}", "-")
    markers = list(FINAL_ANSWER_MARKER.finditer(response))

    if markers:
        answer_text = response[markers[-1].end():]
    else:
        conclusions = list(CONCLUSION_MARKER.finditer(response))
        if not conclusions:
            return None
        answer_text = response[conclusions[-1].start():]
    values = [
        (match, parse_value(match))
        for match in ANSWER_VALUE.finditer(answer_text)
    ]
    values = [(match, value) for match, value in values if value is not None]

    if not values:
        return None

    distinct_values = {value for _, value in values}
    if len(distinct_values) == 1:
        return distinct_values.pop()

    bold_values = [
        parse_value(match)
        for segment in BOLD_SEGMENT.findall(answer_text)
        for match in ANSWER_VALUE.finditer(segment)
    ]
    bold_values = [value for value in bold_values if value is not None]
    if bold_values and len(set(bold_values)) == 1:
        return bold_values[0]

    explicitly_marked = []
    for match, value in values:
        prefix = answer_text[:match.start()]
        marked_as_answer = (
            prefix.rstrip().endswith("=")
            or ANSWER_CUE.search(prefix)
            or PROFIT_OF_CUE.search(prefix)
            or (
                "$" in match.group()
                and MONEY_ACTION_CUE.search(prefix)
            )
        )
        if marked_as_answer:
            explicitly_marked.append(value)

    distinct_marked_values = set(explicitly_marked)
    if len(distinct_marked_values) == 1:
        return distinct_marked_values.pop()

    unit_values = {
        value
        for match, value in values
        if ANSWER_UNIT_SUFFIX.match(answer_text, match.end())
        and ANSWER_UNIT_ACTION_CUE.search(answer_text[:match.start()])
    }
    if len(unit_values) == 1:
        return unit_values.pop()

    leading_text = answer_text.lstrip(" \t\r\n*#")
    leading_value = ANSWER_VALUE.match(leading_text)
    if leading_value is not None:
        value = parse_value(leading_value)
        if value is not None:
            return value

    return None

if __name__ == "__main__":
    test_cases = [
        ("Final answer: 18", 18),
        ("Final answer: 18.", 18),
        ("Final answer: $1,200", 1200),
        ("**Final answer:** 18", 18),
        ("**Final answer**: 18", 18),
        ("**Final answer: 18**", 18),
        ("Final answer: 18 eggs", 18),
        ("Final answer: Josh made a profit of $50,000.", 50000),
        ("Final answer: Billy sold 5 DVDs on Tuesday.", 5),
        ("Final answer: 1/2", 0.5),
        ("Final answer: \\frac{3}{4}", 0.75),
        ("Final answer: \\boxed{1,250}", 1250),
        ("Final answer: 1 1/2", 1.5),
        ("Final answer: The result is 24, using 5 + 19.", 24),
        ("Final answer: Sold 5 boxes for $20, total is $100.", 100),
        ("Final answer: Cynthia will spend $16 after 60 days.", 16),
        ("Final answer: There were 5 boxes and 2 shelves.", None),
        ("Final answer: 5 boxes cost $20.", 20),
        ("Final answer: We paid $20 for 5 items.", None),
        ("Final answer: 1e3", 1000),
        ("Final answer: 5 / 0", None),
        ("Final answer: \\boxed{18}", 18),
        ("Final answer: -5", -5),
        ("Final answer: 7.50", 7.5),
        ("Final answer is 42.", 42),
        ("FINAL ANSWER: 9", 9),
        ("Final answer: 5\n...\nFinal answer: 8", 8),
        ("Final answer: <number>", None),
        ("Therefore, the total is 104 hours.", 104),
        ("Thus, the maximum number of boxes is 83.", 83),
        ("Therefore, the final price is $58.75.", 58.75),
        ("Therefore, the answer is 42 using 6 times 7.", 42),
        (
            "Therefore, Marissa needs to walk at a speed of **6 miles per hour** "
            "to achieve her desired average speed of 4 miles per hour.",
            6,
        ),
        ("**Final answer:** Terry spends $75.00 over 30 days.", 75),
        ("Final answer: Charlie's net profit for 20 candles is $30.00.", 30),
        (
            "Final answer: Marcy's annual pension after 30 years will be "
            "$1,050,000.",
            1050000,
        ),
        (
            "### Final answer:\nVincent saves $6 by buying 18 flowers.",
            6,
        ),
        (
            "### Final answer:\nVincent saves $6 by buying 18 flowers "
            "at the better price (packages of 2).",
            6,
        ),
        (
            "Final answer: 0 cars drove through the jam in the first 15 minutes.",
            0,
        ),
        ("Final answer: the profit is $125, while the other plan earns $96.", 125),
        ("Final answer: Claire will eat 7 dozens of eggs in 4 weeks.", 7),
        (
            "Final answer: the mixture contains 15 liters of water, or 62.5%.",
            15,
        ),
        ("Final answer: Allen's age 10 years from now is 109.", 109),
        ("Final answer: Tracy obtained 8 pieces that are 6 inches long.", 8),
        ("Final answer: Jim spends 36 hours watching TV in 4 weeks.", 36),
        ("Final answer: It takes Tom 0.8 hours to get back.", 0.8),
        ("Final answer: Judy makes $7,425 in 1 week.", 7425),
        ("Final answer: Shiela will pay $255 each month for 3 months.", 255),
        ("Final answer: Gerald can run the 400-meter hurdles in 36 seconds.", 36),
        ("Final answer: John is 135 miles away at the end of 4 hours.", None),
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
