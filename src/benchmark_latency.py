"""E3: memory, latency and throughput for one precision.

Usage (one precision per process, on an otherwise idle GPU):
    python src/benchmark_latency.py --precision fp16
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import MODEL_NAME
from generation_utils import load_jsonl
from model_utils import load_model, load_tokenizer

# same prompt as generation_utils.py
PROMPT = """Solve the following math problem.
Think step by step. End your response with a final line that starts with "Final answer:" and contains only the number, with no words, units, or currency symbols.

Problem:
{question}
"""

MB = 1024 ** 2


def timed_generate(model, tokenizer, inputs, new_tokens):
    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            min_new_tokens=new_tokens,
            max_new_tokens=new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    # every run must produce exactly new_tokens tokens, otherwise times are not comparable
    assert out.shape[1] - inputs["input_ids"].shape[1] == new_tokens
    return elapsed


parser = argparse.ArgumentParser()
parser.add_argument("--precision", required=True, choices=["fp16", "int8", "nf4"])
parser.add_argument("--input", default="data/gsm8k_pilot100.jsonl")
parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
parser.add_argument("--new-tokens", type=int, default=128)
parser.add_argument("--warmups", type=int, default=2)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--out", default=None)
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("This benchmark needs a CUDA GPU.")

out_path = Path(args.out or f"results/e3_{args.precision}.csv")
raw_path = out_path.with_name(out_path.stem + "_raw.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)

# the same first problems for every precision
questions = [r["question"] for r in load_jsonl(args.input)[:max(args.batch_sizes)]]

# weight memory is read right after loading, before any generation
torch.cuda.empty_cache()
mem_before = torch.cuda.memory_allocated() / MB
if mem_before > 1:
    print(f"Warning: {mem_before:.0f} MB already allocated, use a fresh process")

tokenizer = load_tokenizer()
model = load_model(args.precision)
weights_mb = torch.cuda.memory_allocated() / MB - mem_before
footprint_mb = model.get_memory_footprint() / MB
gpu = torch.cuda.get_device_name(0)
print(gpu, args.precision)
print(f"weights: {weights_mb:.1f} MB (HF footprint {footprint_mb:.1f} MB)")

prompts = []
for q in questions:
    messages = [{"role": "user", "content": PROMPT.format(question=q)}]
    prompts.append(
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    )

summary_rows = []
raw_rows = []

for bs in args.batch_sizes:
    inputs = tokenizer(
        prompts[:bs],
        padding=True,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    print(f"\nbatch size {bs}, prompt length {inputs['input_ids'].shape[1]}")

    torch.cuda.reset_peak_memory_stats()

    for _ in range(args.warmups):
        timed_generate(model, tokenizer, inputs, args.new_tokens)

    times = []
    for i in range(args.repeats):
        t = timed_generate(model, tokenizer, inputs, args.new_tokens)
        times.append(t)
        raw_rows.append({
            "precision": args.precision,
            "batch_size": bs,
            "repeat": i + 1,
            "latency_s": t,
            "tokens_per_s": bs * args.new_tokens / t,
        })
        print(f"  repeat {i + 1}: {t:.3f} s")

    times = np.array(times)
    tps = bs * args.new_tokens / times
    ddof = 1 if len(times) > 1 else 0

    summary_rows.append({
        "precision": args.precision,
        "batch_size": bs,
        "new_tokens": args.new_tokens,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "latency_mean_s": times.mean(),
        "latency_std_s": times.std(ddof=ddof),
        "ms_per_token_step": 1000 * (times / args.new_tokens).mean(),
        "tokens_per_s_mean": tps.mean(),
        "tokens_per_s_std": tps.std(ddof=ddof),
        "peak_memory_mb": torch.cuda.max_memory_allocated() / MB,
        "weights_memory_mb": weights_mb,
        "model_footprint_mb": footprint_mb,
        "gpu": gpu,
        "model": MODEL_NAME,
    })

summary = pd.DataFrame(summary_rows)
summary.to_csv(out_path, index=False)
pd.DataFrame(raw_rows).to_csv(raw_path, index=False)

print()
print(summary.drop(columns=["gpu", "model"]).round(3).to_string(index=False))
print(f"\nsaved {out_path} and {raw_path}")
