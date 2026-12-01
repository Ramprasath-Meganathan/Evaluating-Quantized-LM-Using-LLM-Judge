# Evaluating Quantized Language Models Using an LLM Judge

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ramprasath-Meganathan/Evaluating-Quantized-LM-Using-LLM-Judge/blob/main/LLM_Judge.ipynb)

## Overview

Post-training quantization lets small language models run on consumer GPUs, but it can cost accuracy, especially on multi-step reasoning. This project measures that cost for **Qwen2.5-1.5B-Instruct** on **GSM8K** at three weight precisions (FP16, 8-bit LLM.int8(), 4-bit NF4) on a single Colab T4 GPU. It also tests whether a separate LLM judge, which never sees the reference answer, can detect the accuracy loss that exact-match grading finds.

It builds on Li et al., *Evaluating Quantized Large Language Models* (ICML 2024, arXiv:2402.18158). That study covers models from 125M to 180B parameters with different quantizers, so results here are not directly comparable with its tables.

**Research questions**

1. **Cost of quantization.** How do accuracy (exact match), memory and latency change from FP16 to 8-bit to 4-bit?
2. **Where the loss occurs.** Does accuracy drop more on problems that need more reasoning steps, and what kinds of errors appear?
3. **Detectability.** Can an independent judge model, given only the question and the response, find the degraded answers?

## Status

| Experiment | What it measures | Status |
|---|---|---|
| E0 | Baseline sanity check (FP16, 100 problems, manual check of the grader) | **Done** |
| E1 | Accuracy per variant, paired tests, answer flips | Waiting for the three full generation runs |
| E2 | Accuracy loss by number of reasoning steps | Waiting for the full runs |
| E3 | Peak memory, latency, throughput | Needs a separate benchmark script (not yet written) |
| E4 | No-answer, truncation, repetition, output length | Waiting for the full runs |
| E5 | LLM judge vs exact match | Needs `src/judge.py` (not yet written) |
| E6 | Manual error analysis of flipped problems | After E1 and E5 |
| E7 (optional) | Accuracy per GB with a larger 4-bit model | Not planned |

## Setup

### Models

| Role | Model | Precision |
|---|---|---|
| Tested model | `Qwen/Qwen2.5-1.5B-Instruct` | FP16, 8-bit (LLM.int8()), 4-bit (NF4, double quantization, FP16 compute) |
| Judge (planned) | `microsoft/Phi-3.5-mini-instruct` | FP16, run after generation so the two never share the GPU |

All variants load the non-quantized layers (embeddings, norms, head) in float16, so precision of the linear-layer weights is the only intended difference.

### Data

GSM8K test split (1,319 problems), loaded from `openai/gsm8k` and converted to `data/gsm8k_clean.jsonl` with these fields: `problem_id`, `question`, `reference_solution`, `reference_answer` (the number after `####`, commas removed), and `reasoning_step_count` (non-empty lines in the reference solution).

### Frozen configuration

These settings are fixed for every variant. Changing any of them means re-running all variants.

| Setting | Value |
|---|---|
| Decoding | Greedy (`do_sample=False`) with `repetition_penalty=1.0`. The model's default generation config sets 1.1, so it is overridden. |
| `max_new_tokens` | 768 |
| Batch size | 32, same problem order for every variant |
| Padding | Left padding, pad token `<\|endoftext\|>` (151643), stop token `<\|im_end\|>` (151645) |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 (14.56 GB) |

**Prompt** (zero-shot, sent as one user message through the chat template):

```
Solve the following math problem.
Think step by step. End your response with a final line that starts with "Final answer:" and contains only the number, with no words, units, or currency symbols.

Problem:
{question}
```

**Answer extraction** (`src/extract_answers.py`) is deliberately strict. It takes the number immediately after the last "Final answer" (allowing `:`, `**`, `$`, `\boxed{`). A sentence before the number, or no "Final answer" line at all, returns `None`. A `None` is graded wrong and is counted as a format failure in E4 instead of being guessed.

## Repository layout

```
.
├── LLM_Judge.ipynb          # Colab notebook: setup, data prep, pilot runs, grading
├── README.md
├── requirements.txt
├── src/
│   ├── config.py            # model name, seed, token limit, batch size, dtype
│   ├── model_utils.py       # tokenizer and FP16 / 8-bit / NF4 model loading
│   ├── generation_utils.py  # prompt, batched generation, resume helpers
│   ├── run_generation.py    # generation runner (one precision per run)
│   ├── extract_answers.py   # strict final-answer extractor (+ self-test)
│   ├── grading.py           # exact-match grading and summary
│   ├── prepare_data.py      # planned (data prep currently lives in the notebook)
│   ├── judge.py             # planned (E5)
│   └── analysis.py          # planned (E1, E2, E4 statistics)
├── data/                    # created by the notebook (gsm8k_clean.jsonl, pilot files)
└── results/                 # generation outputs, graded CSVs, metrics
```

## How to run

```bash
git clone https://github.com/Ramprasath-Meganathan/Evaluating-Quantized-LM-Using-LLM-Judge.git
cd Evaluating-Quantized-LM-Using-LLM-Judge
pip install -r requirements.txt
```

1. **Create the dataset.** Run the "Prepare the Dataset" cell of `LLM_Judge.ipynb`. It writes `data/gsm8k_clean.jsonl`.
2. **Create the 100-problem pilot file** (optional):
   ```bash
   head -n 100 data/gsm8k_clean.jsonl > data/gsm8k_pilot100.jsonl
   ```
3. **Generate** (one fresh process per precision; use `fp16`, `int8` or `nf4`):
   ```bash
   python src/run_generation.py \
     --precision fp16 \
     --input data/gsm8k_pilot100.jsonl \
     --output results/pilot100_fp16_results.jsonl \
     --metrics results/pilot100_fp16_metrics.csv
   ```
4. **Grade:**
   ```bash
   python src/grading.py \
     --results results/pilot100_fp16_results.jsonl \
     --reference data/gsm8k_clean.jsonl \
     --show-none \
     --out results/pilot100_fp16_graded.csv
   ```
5. **Check the extractor:** `python src/extract_answers.py` runs its built-in test cases.

**Notes on re-running.** `run_generation.py` appends to the output file and skips any `problem_id` already in it, so an interrupted run resumes where it stopped. To redo a run with different settings, use a new output file name, since the old file would make every problem look finished. The metrics CSV also appends one row per run. Batches that fail are logged to `results/failed_batches.jsonl`, and a CUDA out-of-memory error stops the run.

## Output files

**Generation results** (`.jsonl`, one row per problem): `problem_id`, `model`, `precision`, `question`, `response`, `output_tokens` (non-pad tokens), `truncated` (no stop token before the limit), `batch_size`, `batch_time_seconds`, `gpu`, `max_new_tokens`, `seed`. Note that `batch_time_seconds` is the time for the whole batch and is repeated on every row in it, so do not sum it across rows.

**Graded results** (`.csv`): `problem_id`, `precision`, `prediction`, `reference`, `correct` (0/1), `has_answer`, `truncated`, `output_tokens`, `reasoning_step_count`, `response`.

**Run metrics** (`.csv`): peak GPU memory, total and per-problem generation time, total output tokens and tokens per second for the run. These come from batched accuracy runs and are not the E3 measurements.

## E0 results (FP16, first 100 test problems)

| Metric | Value |
|---|---|
| Accuracy (exact match) | 77/100 = 77.0% (Wilson 95% CI 67.8 to 84.2%) |
| No extractable answer | 5/100 = 5% (CI 2.2 to 11.2%) |
| Truncated at 768 tokens | 0/100 |
| Accuracy among answered responses | 77/95 = 81.1% |
| Output tokens (mean / median / max) | 217.1 / 217.5 / 560 |
| Hand-check of the grader | 28/28 rows agree with a human reading (22 correct, 4 model errors, 2 format failures); no extractor errors |

- Of the 5 unparseable responses, 4 contained the correct number in the wrong format, so a lenient extractor would score 81%. The strict 77% is the reported figure, and the difference is analyzed in E4.
- In the hand-check, four references looked wrong (problem ids 8, 12, 44, 98). On review, three are model errors and one (id 12) has ambiguous wording. No reference was changed.
- Published accuracy used for comparison: **TODO** (value and source).
- Hand-check rows were chosen by: **TODO** (describe how they were picked). The annotated file is `results/pilot100_fp16_graded_manual20.numbers`.
- Code freeze: commit **TODO** (`git log -1 --format=%h -- src/`).

**Changes made during E0.** The first prompt asked for "your computed numerical result," and the model often wrote a sentence after "Final answer:". A heuristic extractor tuned on the pilot problems scored 73% on those responses, while the strict extractor scored 43%. The prompt was rewritten to ask for the number only, and the strict extractor was kept. The prompt in the proposal (section 7.4) is the earlier wording. The pass criteria for E0 were written after the first pilot results, so they are not pre-registered.

## Reproducibility

- Greedy decoding, the same prompt, batch size and problem order for every variant.
- Every response is saved as it is generated, so grading and analysis can be re-run without a GPU.
- Versions seen in the notebook's install log: Python 3.13, `torch` 2.14.1+cu130, `transformers` 5.22.1. `requirements.txt` is not pinned yet. **TODO:** pin versions from `pip freeze` before the final run.

## Limitations

- Weight-only quantization of one model family, on one benchmark and one GPU type. Activation and KV-cache quantization are not studied.
- LLM.int8() and NF4 differ from the quantizers in the reference study, and Qwen2.5 is not among its models.
- The 100 pilot problems are part of the final 1,319, so prompt and extractor choices were made while seeing them.
- GSM8K labels may contain a small number of errors. They affect all variants equally.
- The judge is a single small model and may not represent other judges.

## References

- S. Li et al. *Evaluating Quantized Large Language Models.* ICML 2024. arXiv:2402.18158.
- K. Cobbe et al. *Training Verifiers to Solve Math Word Problems* (GSM8K). 2021.
- T. Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* 2022.
- T. Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4). 2023.
- L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* 2023.
- Qwen Team. *Qwen2.5* (`Qwen/Qwen2.5-1.5B-Instruct`). 2024.
- Microsoft. *Phi-3.5-mini-instruct.* 2024.

**Code reuse.** The course requires citing any open-source code the repository reuses. **TODO:** list anything adapted from other projects here (for example the reference study's code, LM Evaluation Harness or FastChat, if used).