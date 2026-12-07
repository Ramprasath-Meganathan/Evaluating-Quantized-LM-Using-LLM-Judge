import re

MODEL_ID = "microsoft/Phi-3.5-mini-instruct"


def load_judge():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="eager"
    )

    model.eval()

    return tokenizer, model


def build_judge_prompt(question, response):
    return (
        "Here is a math problem and a student's solution.\n"
        "Is the final answer correct?\n"
        "Reply with exactly one word: CORRECT or INCORRECT.\n\n"
        f"Problem:\n{question}\n\n"
        f"Student's solution:\n{response}"
    )


def judge_response(question, response, tokenizer, model):

    messages = [
        {
            "role": "user",
            "content": build_judge_prompt(question, response)
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(model.device)

    import torch
    with torch.inference_mode():
        outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]

    raw_output = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    match = re.match(
        r"^(CORRECT|INCORRECT)\b",
        raw_output.upper()
    )

    verdict = match.group(1) if match else "INVALID"

    return verdict, raw_output

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["fp16", "int8", "nf4"]

def response_hash(record):
    payload = json.dumps([record["question"], record["response"]], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()

def load_records(pilot=False):
    records, questions = [], None
    for variant in (["fp16"] if pilot else VARIANTS):
        path = ROOT / "results" / ("pilot/pilot100_fp16_results.jsonl" if pilot else f"{variant}/full_{variant}_results.jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        q = {r["problem_id"]: r["question"] for r in rows}
        expected = 100 if pilot else 1319
        if len(rows) != expected or len(q) != expected or any(r["precision"] != variant for r in rows):
            raise ValueError(f"Invalid input: {path}")
        if questions is not None and q != questions:
            raise ValueError("Questions differ across precisions")
        questions = q
        records.extend(rows)
    random.Random(42).shuffle(records)
    return records

def read_checkpoint(path, records):
    expected = {(r["problem_id"], r["precision"]): response_hash(r) for r in records}
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            key = (r["problem_id"], r["precision"])
            if key in rows or expected.get(key) != r["response_hash"] or r["judge_model"] != MODEL_ID or r["verdict"] not in {"CORRECT", "INCORRECT", "INVALID"}:
                raise ValueError(f"Invalid or stale checkpoint row: {key}")
            match = re.match(r"^(CORRECT|INCORRECT)\b", r["raw_output"].strip().upper())
            if r["verdict"] != (match.group(1) if match else "INVALID"):
                raise ValueError(f"Verdict mismatch: {key}")
            rows[key] = r
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(args.pilot)
    done = read_checkpoint(args.output, records)
    pending = [r for r in records if (r["problem_id"], r["precision"]) not in done]
    print(f"Verified {len(done)} existing rows; {len(pending)} pending")
    if pending:
        from tqdm.auto import tqdm
        tokenizer, model = load_judge()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # A complete final JSON row may lack a newline after interruption.
        if args.output.exists() and args.output.stat().st_size:
            with args.output.open("rb+") as f:
                f.seek(-1, 2)
                if f.read() != b"\n": f.write(b"\n")
        with args.output.open("a") as f:
            for r in tqdm(pending):
                verdict, raw = judge_response(r["question"], r["response"], tokenizer, model)
                result = dict(problem_id=r["problem_id"], precision=r["precision"], judge_model=MODEL_ID, response_hash=response_hash(r), verdict=verdict, raw_output=raw)
                f.write(json.dumps(result) + "\n")
                f.flush()
    if len(read_checkpoint(args.output, records)) != len(records):
        raise ValueError("Incomplete evaluation")
    print("All verdicts verified")

if __name__ == "__main__":
    main()
