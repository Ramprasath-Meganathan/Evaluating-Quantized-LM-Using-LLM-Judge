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
| Full generation | FP16, 8-bit and NF4 on all 1,319 GSM8K test problems, exact-match graded | **Done** (see "Full-run results") |
| E1 | Accuracy per variant, paired tests, answer flips | **Done** (`src/analysis.py`) |
| E2 | Accuracy loss by number of reasoning steps | **Done** (`src/analysis.py`) |
| E3 | Weight memory, peak memory, latency, throughput | **Done** (`src/benchmark_latency.py`) |
| E4 | No-answer, truncation, repetition, output length | Done by Asneem (`src/analysis_e4.py`); results to be added below |
| E5 | LLM judge vs exact match | Done by Asneem (`src/judge.py`, `src/analysis_e5.py`); results to be added below |
| E6 | Manual error analysis of flipped problems | In progress (Asneem), uses `results/flipped_ids.csv` |
| E7 (optional) | Accuracy per GB with a larger 4-bit model | Not planned |

## Setup

### Models

| Role | Model | Precision |
|---|---|---|
| Tested model | `Qwen/Qwen2.5-1.5B-Instruct` | FP16, 8-bit (LLM.int8()), 4-bit (NF4, double quantization, FP16 compute) |
| Judge | `microsoft/Phi-3.5-mini-instruct` | FP16, run after generation so the two never share the GPU |

All variants load the non-quantized layers (embeddings, norms, head) in float16, so precision of the linear-layer weights is the only intended difference.

### Data

GSM8K test split (1,319 problems), loaded from `openai/gsm8k` and converted to `data/gsm8k_clean.jsonl` with these fields: `problem_id`, `question`, `reference_solution`, `reference_answer` (the number after `####`, commas removed), and `reasoning_step_count` (non-empty lines in the reference solution). The 100-problem pilot file `data/gsm8k_pilot100.jsonl` holds the first 100 problems.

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
├── LLM_Judge.ipynb          # Colab notebook: setup, data prep, E0 pilot, full runs, grading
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
│   ├── benchmark_latency.py # E3: memory and latency, one precision per process
│   ├── judge.py             # E5: Phi-3.5-mini judge
│   ├── analysis.py          # E1 and E2 statistics
│   ├── analysis_e4.py       # E4
│   └── analysis_e5.py       # E5 statistics
├── data/                    # gsm8k_clean.jsonl (1,319 problems), gsm8k_pilot100.jsonl
└── results/
    ├── pilot/               # E0: pilot100_fp16_{results.jsonl, metrics.csv, graded.csv, graded_manual20.csv}
    ├── fp16/                # full_fp16_{results.jsonl, gpu_metrics.csv, graded.csv}
    ├── int8/                # full_int8_{results.jsonl, gpu_metrics.csv, graded.csv}
    ├── nf4/                 # full_nf4_{results.jsonl, gpu_metrics.csv, graded.csv}
    ├── e1_summary.csv, e1_pairs.csv, flipped_ids.csv     # E1
    ├── e2_by_steps.csv, e2_trend.csv                     # E2
    └── e3_{fp16,int8,nf4}.csv (+ _raw.csv)               # E3
```

## How to run

```bash
git clone https://github.com/Ramprasath-Meganathan/Evaluating-Quantized-LM-Using-LLM-Judge.git
cd Evaluating-Quantized-LM-Using-LLM-Judge
pip install -r requirements.txt
mkdir -p results/pilot results/fp16 results/int8 results/nf4
```

1. **Create the dataset.** Run the "Prepare the Dataset" cell of `LLM_Judge.ipynb`. It writes `data/gsm8k_clean.jsonl`, and the next cell writes the 100-problem pilot file `data/gsm8k_pilot100.jsonl`.
2. **E0 pilot** (FP16, 100 problems):
   ```bash
   python src/run_generation.py \
     --precision fp16 \
     --input data/gsm8k_pilot100.jsonl \
     --output results/pilot/pilot100_fp16_results.jsonl \
     --metrics results/pilot/pilot100_fp16_metrics.csv

   python src/grading.py \
     --results results/pilot/pilot100_fp16_results.jsonl \
     --reference data/gsm8k_clean.jsonl \
     --show-none \
     --out results/pilot/pilot100_fp16_graded.csv
   ```
3. **Full runs.** One fresh process per precision (`fp16`, `int8` or `nf4`; shown for `fp16`, replace the name in all three paths for the others):
   ```bash
   python src/run_generation.py \
     --precision fp16 \
     --input data/gsm8k_clean.jsonl \
     --output results/fp16/full_fp16_results.jsonl \
     --metrics results/fp16/full_fp16_gpu_metrics.csv
   ```
4. **Grade each full run** (check that the row count is 1319 first, with `wc -l`):
   ```bash
   python src/grading.py \
     --results results/fp16/full_fp16_results.jsonl \
     --reference data/gsm8k_clean.jsonl \
     --out results/fp16/full_fp16_graded.csv
   ```
   Add `--show-none` to print the end of every response with no extractable answer. On a full run this is about 130 to 160 rows, so it is off by default here.
5. **E1 and E2** (CPU only, reads the three graded files):
   ```bash
   python src/analysis.py
   ```
   Options: `--bootstrap 10000`, `--seed 42`, `--threshold-points 3.0`.
6. **E3 latency and memory.** One fresh process per precision, so memory numbers do not mix:
   ```bash
   python src/benchmark_latency.py --precision fp16
   python src/benchmark_latency.py --precision int8
   python src/benchmark_latency.py --precision nf4
   ```
   It uses batch sizes 1 and 32, exactly 128 new tokens (`min_new_tokens=max_new_tokens=128`), 2 warm-up calls and 5 timed repeats with `torch.cuda.synchronize()` around each call. `bitsandbytes` must be installed in the session for `int8` and `nf4`.
7. **Check the extractor:** `python src/extract_answers.py` runs its built-in test cases.

**Notes on re-running.** `run_generation.py` appends to the output file and skips any `problem_id` already in it, so an interrupted run resumes where it stopped. To redo a run with different settings, use a new output file name, since the old file would make every problem look finished. The metrics CSV also appends one row per run. Batches that fail are logged to `results/failed_batches.jsonl`, and a CUDA out-of-memory error stops the run.

## Output files

**Generation results** (`.jsonl`, one row per problem): `problem_id`, `model`, `precision`, `question`, `response`, `output_tokens` (non-pad tokens), `truncated` (no stop token before the limit), `batch_size`, `batch_time_seconds`, `gpu`, `max_new_tokens`, `seed`. Note that `batch_time_seconds` is the time for the whole batch and is repeated on every row in it, so do not sum it across rows.

**Graded results** (`.csv`): `problem_id`, `precision`, `prediction`, `reference`, `correct` (0/1), `has_answer`, `truncated`, `output_tokens`, `reasoning_step_count`, `response`.

**Run metrics** (`.csv`): peak GPU memory, total and per-problem generation time, total output tokens and tokens per second for the run. These come from batch-32 accuracy runs and are not the E3 measurements.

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
- The first 100 problems turned out easier than the full set (77% here vs 66.4% on all 1,319), so **E0 is a pipeline check, not the FP16 result**. Use the full-run table below for results.
- Published accuracy used for comparison: **TODO** (value and source).
- Hand-check rows were chosen by: **TODO** (describe how they were picked). The annotated file is `results/pilot/pilot100_fp16_graded_manual20.csv`.
- Code freeze: commit **TODO** (`git log -1 --format=%h -- src/`).

**Changes made during E0.** The first prompt asked for "your computed numerical result," and the model often wrote a sentence after "Final answer:". A heuristic extractor tuned on the pilot problems scored 73% on those responses, while the strict extractor scored 43%. The prompt was rewritten to ask for the number only, and the strict extractor was kept. The prompt in the proposal (section 7.4) is the earlier wording. The pass criteria for E0 were written after the first pilot results, so they are not pre-registered.

## Full-run results (all 1,319 problems, exact match)

| Variant | Accuracy | No final answer | Truncated | Mean output tokens |
|---|---|---|---|---|
| FP16 | 66.4% | 9.9% | 0.2% | 219.0 |
| 8-bit (LLM.int8()) | 64.9% | 11.6% | 0.5% | 215.2 |
| 4-bit (NF4) | 57.2% | 12.1% | 0.5% | 190.1 |

Source: the grading summaries in `results/<variant>/full_<variant>_graded.csv`. These are the raw rates; tests and intervals are in the E1 section.

- **No final answer is about 10 to 12% for every variant, roughly double the E0 rate.** Many of these are responses that wrote words after "Final answer:", which the strict extractor rejects, so part of each accuracy gap is formatting rather than reasoning. E4 separates the two.
- **Speed and memory are not E3 results.** The `*_gpu_metrics.csv` files come from batch-32 accuracy runs and are only a rough preview.

## E1 results (accuracy and paired tests)

Paired tests use the same 1,319 problems for every variant. McNemar is the exact test with Holm correction across the three comparisons. A drop counts as practically meaningful when it is at least 3 points and Holm p < 0.05.

| Comparison | Drop (points) | Meets 3-point rule | Note |
|---|---|---|---|
| FP16 to NF4 | 9.2 | Yes | Holm p < 0.001 |
| FP16 to 8-bit | 1.5 | No | p = 0.198, not significant; 218 discordant problems, flips go both ways |

- The thresholds and the decision rule were written after the aggregate accuracies were seen, so they are not pre-registered.
- Wilson CIs, bootstrap CIs and the per-pair flip counts are in `results/e1_summary.csv` and `results/e1_pairs.csv`. **TODO:** copy the CI columns into this table.
- Problems FP16 solved but a quantized variant missed are listed in `results/flipped_ids.csv` and feed E6.
- Part of each gap is formatting: the strict extractor scores a correct number inside a sentence as wrong. E4 separates this from reasoning errors.

## E2 results (loss by reasoning steps)

Problems are grouped by the number of lines in the reference solution (2, 3, 4, 5 or more). A logistic regression over the problems FP16 solved tests whether NF4 loses more as steps increase (5+ coded as 5).

- NF4 loss grows with steps: odds ratio **1.20 per step**, p = 0.0085.
- The per-group drops in `results/e2_by_steps.csv` are not monotone and have wide intervals, so the trend is modest evidence, not a clean staircase.

## E3 results (memory and speed, Tesla T4)

| Variant | Weight memory |
|---|---|
| FP16 | 2,944 MB |
| 8-bit | 1,702 MB |
| NF4 | 1,100 MB |

- On this T4, 8-bit generation is about 4x slower than FP16, and NF4 is about 1.3 to 1.6x slower. Quantization saved memory but not time on this setup. The likely cause is dequantization overhead, which this project did not test.
- **TODO:** paste the full table from `results/e3_{fp16,int8,nf4}.csv` (latency mean and std, ms per token, tokens per second, peak memory for batch sizes 1 and 32). Check that `latency_std_s` is small against the mean.
- The batch-32 memory and speed in the `*_gpu_metrics.csv` accuracy runs are not E3 numbers.

## E4 to E6 results

**TODO (Asneem):** E4 table (no-answer, truncation, repetition, output length), E5 results (judge sensitivity, specificity, Cohen's kappa against exact match), and the E6 error-category counts from `results/e6_error_analysis.csv`.

## Reproducibility

- Greedy decoding, the same prompt, batch size and problem order for every variant.
- Every response is saved as it is generated, so grading and analysis can be re-run without a GPU.
- Versions seen in the notebook's install log: Python 3.13, `torch` 2.14.1+cu130, `transformers` 5.22.1. `requirements.txt` is not pinned yet. **TODO:** pin versions from `pip freeze` before the final run.

## Limitations

- Weight-only quantization of one model family, on one benchmark and one GPU type. Activation and KV-cache quantization are not studied.
- LLM.int8() and NF4 differ from the quantizers in the reference study, and Qwen2.5 is not among its models.
- The 100 pilot problems are part of the final 1,319, so prompt and extractor choices were made while seeing them.
- GSM8K labels may contain a small number of errors. They affect all variants equally.
- The strict extractor counts a response with words after "Final answer:" as wrong, so accuracy reflects instruction-following as well as reasoning.
- The judge is a single small model and may not represent other judges.

## References

- S. Li et al. *Evaluating Quantized Large Language Models.* ICML 2024. arXiv:2402.18158.
- K. Cobbe et al. *Training Verifiers to Solve Math Word Problems* (GSM8K). 2021.
- T. Dettmers et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* 2022.
- T. Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4). 2023.
- L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* 2023.
- Qwen Team. *Qwen2.5* (`Qwen/Qwen2.5-1.5B-Instruct`). 2024.
- Microsoft. *Phi-3.5-mini-instruct.* 2024.
