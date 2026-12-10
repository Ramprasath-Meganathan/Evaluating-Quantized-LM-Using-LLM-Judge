"""GPT-OSS-120B judge through the Groq API.

The judge only sees the question and the response. Verdicts are appended to a
jsonl file one at a time, so a run that stops (rate limit, disconnect) can be
started again and it skips what is already saved.
"""

import hashlib
import json
import time
from pathlib import Path

MODEL = "openai/gpt-oss-120b"
VALID = ["CORRECT", "INCORRECT"]
KEYS = ["problem_id", "precision", "response_hash"]

# saved with every row, so rows from a different setup are caught when reading back
SETTINGS = {
    "temperature": 0,
    "reasoning_effort": "medium",
    "max_completion_tokens": 1536,
    "prompt_version": "independent_solver_v1",
}

# ask Groq for JSON with a single field, verdict = CORRECT or INCORRECT
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judge_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"verdict": {"type": "string", "enum": VALID}},
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}


def response_hash(row):
    # ties a verdict to the exact question + response it was given
    text = json.dumps([row["question"], row["response"]], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def key(row):
    return tuple(row[k] for k in KEYS)


def parse(raw, finish):
    # cut-off outputs (finish == "length") count as INVALID
    try:
        value = json.loads(raw)["verdict"]
    except (ValueError, KeyError, TypeError):
        return "INVALID"
    if value in VALID and finish != "length":
        return value
    return "INVALID"


def read_checkpoint(path, expected):
    rows = {}
    if not Path(path).exists():
        return rows

    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        k = key(row)
        if k not in expected or k in rows or row["model"] != MODEL or row["settings"] != SETTINGS:
            raise ValueError(f"Unexpected/duplicate/config mismatch: {k}")
        if row["verdict"] != parse(row["raw_output"], row.get("finish_reason")):
            raise ValueError(f"Verdict mismatch: {k}")
        rows[k] = row
    return rows


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as f:
        # if the last write was cut off before the newline, add it first
        if path.stat().st_size:
            with path.open("rb") as b:
                b.seek(-1, 2)
                if b.read() != b"\n":
                    f.write("\n")
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def evaluate(client, records, path, expected, max_new=100, interval=15):
    """Judge up to max_new records that are not saved yet, at most one request every `interval` seconds."""
    from groq import APIConnectionError, APIStatusError
    from tqdm.auto import tqdm

    done = read_checkpoint(path, expected)
    pending = [r for r in records if key(r) not in done][:max_new]
    print("New requests scheduled:", len(pending), "| already saved:", len(done))
    stop_reason = "Request batch finished"

    for r in tqdm(pending, desc="GPT-OSS blind judge"):
        prompt = (
            "Solve the problem independently, then compare the calculated answer with the student final answer. "
            "Check arithmetic, quantities, units and all conditions. Judge mathematical correctness, not writing style. "
            "Return the verdict as structured JSON.\n\nProblem:\n" + r["question"]
            + "\n\nStudent solution:\n" + r["response"]
        )
        start = time.monotonic()
        result = None

        # up to 5 tries; stop the whole run on a long rate limit or repeated server errors
        for attempt in range(5):
            try:
                result = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    reasoning_effort=SETTINGS["reasoning_effort"],
                    max_completion_tokens=SETTINGS["max_completion_tokens"],
                    response_format=SCHEMA,
                )
                break
            except APIStatusError as exc:
                code = exc.status_code
                if code == 429:
                    try:
                        delay = max(5, float(exc.response.headers.get("retry-after", "30")))
                    except (TypeError, ValueError):
                        delay = 30
                    if delay > 90 or attempt == 4:
                        stop_reason = "Rate/quota limit; resume when permitted"
                        break
                elif code in (500, 502, 503, 504):
                    if attempt == 4:
                        stop_reason = f"API unavailable ({code})"
                        break
                    delay = min(60, 5 * 2 ** attempt)
                else:
                    raise
                print(f"API {code}; retry in {delay}s")
                time.sleep(delay)
            except APIConnectionError:
                if attempt == 4:
                    stop_reason = "Connection failed; resume later"
                    break
                time.sleep(min(60, 5 * 2 ** attempt))

        if result is None:
            break

        choice = result.choices[0]
        raw = choice.message.content or ""
        usage = result.usage
        row = {
            **dict(zip(KEYS, key(r))),
            "model": MODEL,
            "served_model": result.model,
            "settings": SETTINGS.copy(),
            "verdict": parse(raw, choice.finish_reason),
            "raw_output": raw,
            "finish_reason": choice.finish_reason,
            "seconds": time.monotonic() - start,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
        append(path, row)
        time.sleep(max(0, interval - (time.monotonic() - start)))

    done = read_checkpoint(path, expected)
    print(stop_reason, "| total checkpoint rows:", len(done), "/", len(expected))
    return done
