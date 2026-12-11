# Evaluating Quantized Language Models Using an LLM Judge

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ramprasath-Meganathan/Evaluating-Quantized-LM-Using-LLM-Judge/blob/main/LLM_Judge_Final_Submission.ipynb)

We quantize Qwen2.5-1.5B-Instruct to 8-bit (LLM.int8()) and 4-bit (NF4) with bitsandbytes and run all three versions (FP16, 8-bit, NF4) on the full GSM8K test set on a single Colab T4. We look at three things:

1. How much accuracy, memory and speed change when going from FP16 to 8-bit to 4-bit.
2. Where the accuracy is lost: longer reasoning chains, and what kind of mistakes.
3. Whether a separate LLM judge that never sees the reference answer can pick up the same drop that exact-match grading finds.

The project builds on Li et al., *Evaluating Quantized Large Language Models* (ICML 2024). They cover models from 125M to 180B parameters with their own quantizers, so our numbers are not directly comparable with their tables.

## Main results

| | FP16 | 8-bit | NF4 |
|---|---|---|---|
| GSM8K accuracy (exact match, n = 1,319) | 66.4% | 64.9% | 57.2% |
| Wilson 95% CI | 63.8 to 68.9 | 62.3 to 67.4 | 54.6 to 59.9 |
| Accuracy on responses with a parsable answer | 73.7% | 73.4% | 65.1% |
| Weight memory | 2,944 MB | 1,702 MB | 1,100 MB |
| Latency, batch 1, 128 tokens | 4.22 s | 18.92 s | 6.64 s |
| Accuracy estimated by Phi-3.5-mini judge | 93.4% | 92.1% | 88.4% |

- The 8-bit model is not significantly worse than FP16 (1.5 points, p = 0.198). NF4 loses 9.2 points (p < 0.001).
- NF4 is significantly worse than FP16 in every reasoning-step group. It loses more on problems with more steps (odds ratio 1.20 per step, p = 0.0085), but this trend goes away once question length is controlled for (odds ratio 1.01, p = 0.87), so longer questions explain it at least as well as more steps.
- Quantization saved memory but made generation slower on the T4: 8-bit was about 4x slower than FP16, NF4 about 1.3 to 1.6x slower.
- The Phi-3.5-mini judge accepts almost everything. It sees a 5.0-point gap between FP16 and NF4 instead of 9.2, and catches 50 of the 236 problems that FP16 solved and NF4 got wrong (21%). We had set targets of a gap error under 2 points and at least 70% detection before running it, and it missed both.
- A larger judge (GPT-OSS-120B through the Groq API) did much better on a 100-response pilot: 83% agreement with exact match and kappa 0.66, against 62% for Phi.

Details for each experiment are below.

## Experiments

| ID | What it measures | Code | Output |
|---|---|---|---|
| E0 | Pipeline check: FP16 on the first 100 problems, grader checked by hand | `run_generation.py`, `grading.py` | `results/pilot/` |
| E1 | Accuracy per variant, paired tests, answer flips | `analysis.py` | `results/e1_*.csv`, `results/flipped_ids.csv` |
| E2 | Accuracy loss by number of reasoning steps, per-group bootstrap CIs, covariate check | `analysis.py` | `results/e2_*.csv` |
| E3 | Weight memory, peak memory, latency, throughput | `benchmark_latency.py` (medians: `analysis.py`) | `results/e3_*.csv` |
| E4 | Missing answers, truncation, repetition, output length, Wilson CIs | `analysis_e4.py` | `results/judge_final/e4_behavior.csv`, `results/e4_behavior_ci.csv` |
| E5 | Phi-3.5-mini judge vs exact match on all 3,957 responses | `judge.py`, `analysis_e5.py` | `results/judge_final/phi_*` |
| E6 | Error analysis of 50 problems FP16 solved and NF4 missed | `analysis_e6.py` | `results/judge_final/e6_*` |
| Judge comparison | Other judges (GPT-OSS-120B, Gemini 2.5 Flash, smaller local models) on a fixed 100-response sample | `judge_gpt_oss.py`, `hybrid_judge.py`, `analysis_e7.py` | `results/judge_final/e7_*`, `judge_selection_history.csv` |

The proposal had an optional E7 that compared a larger 4-bit model with the small FP16 model per GB of memory. We dropped it. The files named `e7_*` belong to the judge comparison, not to that experiment.

## Setup

### Models

| Role | Model | Precision |
|---|---|---|
| Tested model | `Qwen/Qwen2.5-1.5B-Instruct` | FP16, 8-bit (LLM.int8()), 4-bit (NF4 with double quantization, FP16 compute) |
| Main judge | `microsoft/Phi-3.5-mini-instruct` | FP16, run after generation so the two models never share the GPU |
| Extra judge | `openai/gpt-oss-120b` via Groq | temperature 0, medium reasoning effort, JSON output |

All three variants keep embeddings, norms and the output head in FP16, so the precision of the linear-layer weights is the only intended difference.

### Data

GSM8K test split, 1,319 problems, from `openai/gsm8k` on Hugging Face (MIT license). The notebook converts it to `data/gsm8k_clean.jsonl` with these fields:

- `problem_id`
- `question`
- `reference_solution`
- `reference_answer` (the number after `####`, commas removed)
- `reasoning_step_count` (non-empty lines in the reference solution, 2 to 11)

`data/gsm8k_pilot100.jsonl` is the first 100 problems.

### Fixed settings

These are the same for every variant. If one changes, all variants have to be re-run.

| Setting | Value |
|---|---|
| Decoding | Greedy (`do_sample=False`), `repetition_penalty=1.0` (the model's default config sets 1.1, so we override it) |
| `max_new_tokens` | 768 |
| Batch size | 32, same problem order for every variant |
| Padding | Left, pad token `<\|endoftext\|>` (151643), stop token `<\|im_end\|>` (151645) |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 (14.56 GB) |
| Code version | Generation, extraction and grading code last changed in commit `801a9c4`, before the full runs |

Prompt (zero-shot, one user message through the chat template):

```
Solve the following math problem.
Think step by step. End your response with a final line that starts with "Final answer:" and contains only the number, with no words, units, or currency symbols.

Problem:
{question}
```

Answer extraction (`src/extract_answers.py`) is strict on purpose. It takes the number right after the last "Final answer" (it allows `:`, `**`, `$` and `\boxed{` in between). If there are words before the number, or no "Final answer" line at all, it returns `None`, which is graded wrong and counted as a format failure in E4.

Judge prompt (Phi-3.5-mini, same wording as the proposal):

```
Here is a math problem and a student's solution.
Is the final answer correct?
Reply with exactly one word: CORRECT or INCORRECT.

Problem:
{question}

Student's solution:
{response}
```

The judge never sees the reference answer or which variant wrote the response. Responses from all three variants are shuffled together (seed 42) before judging. Any output that does not start with CORRECT or INCORRECT is recorded as INVALID (3 of 3,957).

## Results

### E0: pipeline check (FP16, first 100 problems)

| Metric | Value |
|---|---|
| Accuracy | 77/100 (Wilson CI 67.8 to 84.2%) |
| No parsable answer | 5/100 |
| Truncated at 768 tokens | 0/100 |
| Accuracy among answered | 77/95 = 81.1% |
| Output tokens (mean / median / max) | 217.1 / 217.5 / 560 |
| Hand check of the grader | 28/28 rows agree (22 correct, 4 model errors, 2 format failures), no extractor errors |

The grader was checked by reading 28 pilot responses next to their extracted answer and reference. 20 were sampled in the notebook with `random_state=42` (problems 0, 4, 10, 12, 18, 22, 30, 31, 33, 39, 44, 45, 53, 70, 73, 76, 77, 80, 83, 90). We added 8 more, including 2 of the 5 responses with no parsable answer, so that format failures were covered. All 28 automatic grades matched our reading (22 correct, 4 model errors, 2 format failures), and we found no extractor errors. The check was done by reading the responses, and the individual verdicts were not saved to a file.

For comparison, Qwen reports 73.2% on GSM8K for Qwen2.5-1.5B-Instruct (Qwen2.5 release blog, qwenlm.github.io/blog/qwen2.5-llm; the prompt setup is not given). On the full set our FP16 model gets 66.4%, or 73.7% if we only count responses with a parsable answer. So most of the difference comes from our strict format requirement, not from a broken pipeline.

The first 100 problems turned out to be easier than the full set (77% vs 66.4%), so E0 is only a pipeline check and not the FP16 result.

What we changed during E0: the first prompt asked for "your computed numerical result", and the model often wrote a whole sentence after "Final answer:". A lenient extractor tuned on the pilot scored 73% on those responses and the strict one scored 43%. We rewrote the prompt to ask for the number only and kept the strict extractor. The prompt in section 7.4 of the proposal is the old wording. The E0 pass criteria were written after we saw the first pilot results.

While hand-checking, four reference answers looked wrong (ids 8, 12, 44, 98). Looking again, three were model errors and id 12 is worded ambiguously. We did not change any references.

### E1: accuracy and paired tests

| Variant | Correct | Accuracy | Wilson 95% CI |
|---|---|---|---|
| FP16 | 876 | 66.4% | 63.8 to 68.9 |
| 8-bit | 856 | 64.9% | 62.3 to 67.4 |
| NF4 | 755 | 57.2% | 54.6 to 59.9 |

All variants answer the same 1,319 problems, so the comparisons are paired. We use the exact McNemar test with Holm correction over the three pairs, and a paired bootstrap (10,000 resamples) for the interval on the drop.

| Comparison | Drop (points) | Bootstrap 95% CI | First right only / second right only | Holm p |
|---|---|---|---|---|
| FP16 vs 8-bit | 1.5 | -0.6 to 3.7 | 119 / 99 | 0.198 |
| FP16 vs NF4 | 9.2 | 6.5 to 12.0 | 236 / 115 | < 0.001 |
| 8-bit vs NF4 | 7.7 | 5.0 to 10.4 | 219 / 118 | < 0.001 |

We call a drop meaningful if it is at least 3 points and Holm p < 0.05. NF4 meets that against both FP16 and 8-bit. 8-bit does not: its flips go both ways and roughly cancel out. The 3-point threshold comes from section 8.6 of the proposal, so it was set before any runs.

`results/flipped_ids.csv` lists every problem FP16 solved that 8-bit or NF4 missed. E6 uses it.

### E2: loss by number of reasoning steps

Problems are grouped by the number of lines in the reference solution.

| Steps | n | FP16 | 8-bit | NF4 | 8-bit drop (95% CI) | NF4 drop (95% CI) |
|---|---|---|---|---|---|---|
| 2 | 326 | 74.2% | 73.3% | 66.6% | 0.9 (-2.8 to 4.6) | 7.7 (2.5 to 12.9) |
| 3 | 371 | 72.0% | 68.7% | 62.0% | 3.2 (-1.1 to 7.5) | 10.0 (4.9 to 15.1) |
| 4 | 297 | 63.0% | 59.9% | 51.5% | 3.0 (-1.7 to 7.7) | 11.4 (6.1 to 17.2) |
| 5+ | 325 | 55.4% | 56.6% | 47.7% | -1.2 (-6.2 to 3.4) | 7.7 (1.8 to 13.5) |

The intervals are paired bootstrap intervals inside each group (10,000 resamples, seed 42, `results/e2_group_bootstrap.csv`). NF4 is significantly worse than FP16 in every group; 8-bit is not significantly worse in any group.

Among the 876 problems FP16 solved, a logistic regression of "NF4 got it wrong" on step count (5+ coded as 5) gives an odds ratio of 1.20 per step (95% CI 1.05 to 1.38, p = 0.0085). The per-group drops are not monotone, though.

As a robustness check (proposal section 8.3) we added problem-level covariates to the same regression: question length in words, how many numbers the question contains, and log10 of the reference answer. All three are standardized (`results/e2_trend_covariates.csv`).

| Term | Odds ratio | 95% CI | p |
|---|---|---|---|
| Steps (per step) | 1.01 | 0.87 to 1.18 | 0.87 |
| Question length (per SD) | 1.57 | 1.33 to 1.85 | < 0.001 |
| Numbers in question (per SD) | 1.07 | 0.92 to 1.26 | 0.38 |
| log10 answer size (per SD) | 1.11 | 0.96 to 1.29 | 0.17 |

Step count and question length are correlated (Spearman 0.36 among these problems). With question length in the model the step effect disappears, so we cannot say the extra loss comes from more reasoning steps rather than from longer questions. The proposal did not name the covariates, so we picked these ones.

### E3: memory and speed (Tesla T4)

Each precision runs in a fresh process. Every call produces exactly 128 new tokens (`min_new_tokens = max_new_tokens = 128`), with 2 warm-up calls and 5 timed repeats.

| Variant | Batch | Latency (s, mean ± sd) | ms per token | Tokens/s | Peak memory (MB) | Weights (MB) |
|---|---|---|---|---|---|---|
| FP16 | 1 | 4.22 ± 0.64 | 33.0 | 30.8 | 2,965 | 2,944 |
| FP16 | 32 | 5.83 ± 0.36 | 45.6 | 704 | 3,489 | 2,944 |
| 8-bit | 1 | 18.92 ± 0.54 | 147.8 | 6.8 | 1,740 | 1,702 |
| 8-bit | 32 | 22.84 ± 0.27 | 178.4 | 179 | 2,362 | 1,702 |
| NF4 | 1 | 6.64 ± 1.64 | 51.9 | 20.0 | 1,146 | 1,100 |
| NF4 | 32 | 7.59 ± 0.40 | 59.3 | 541 | 1,646 | 1,100 |

- 8-bit weights take 58% of FP16, not 50%. NF4 takes 37%.
- On this GPU, quantization did not make anything faster. The likely reason is the cost of dequantizing weights during generation, but we did not measure that directly.
- One NF4 batch-1 repeat took 9.5 s while the others took 5.6 to 6.3 s, which explains the large sd in that row. Raw timings are in `results/e3_*_raw.csv`.
- Medians from the same repeats (`results/e3_median.csv`): batch 1 is 3.92 s for FP16 (range 3.88 to 5.36), 18.82 s for 8-bit (18.32 to 19.79) and 6.15 s for NF4 (5.59 to 9.52); batch 32 is 5.87 s, 22.96 s and 7.73 s. Same ordering and conclusions as the means.
- Peak memory comes from `torch.cuda.max_memory_allocated()` only. The `nvidia-smi` cross-check planned in the proposal was not done.
- The `*_gpu_metrics.csv` files next to the full runs come from the batch-32 accuracy runs, not from this benchmark.

### E4: output behavior

| | FP16 | 8-bit | NF4 |
|---|---|---|---|
| No parsable answer | 130 (9.9%) | 153 (11.6%) | 160 (12.1%) |
| ... words after "Final answer:" | 100 (7.6%) | 113 (8.6%) | 96 (7.3%) |
| ... no "Final answer" line | 27 (2.0%) | 33 (2.5%) | 58 (4.4%) |
| ... other format | 3 | 7 | 6 |
| Truncated at 768 tokens | 3 | 6 | 6 |
| Repetition loops (same line 3+ times) | 12 | 8 | 10 |
| Output tokens (mean / median) | 219 / 209 | 215 / 204 | 190 / 174 |
| Accuracy among answered | 73.7% | 73.4% | 65.1% |

About one response in ten breaks the answer format in every variant, so formatting is not what separates them. Among answered responses, FP16 and 8-bit are almost identical, while NF4 is still about 8.5 points lower. The NF4 loss is mostly in the math itself. NF4 also writes shorter answers and more often leaves out the final line.

Wilson 95% intervals for these rates are in `results/e4_behavior_ci.csv`. The no-parsable-answer intervals overlap across variants (FP16 8.4 to 11.6%, NF4 10.5 to 14.0%), so that difference is not clear. The missing final line is: FP16 1.4 to 3.0%, NF4 3.4 to 5.6%. Accuracy among answered is 71.1 to 76.1% for FP16 and 62.4 to 67.8% for NF4.

### E5: Phi-3.5-mini judge vs exact match

| | FP16 | 8-bit | NF4 |
|---|---|---|---|
| Judge says CORRECT | 93.4% | 92.1% | 88.4% |
| Exact-match accuracy | 66.4% | 64.9% | 57.2% |
| Agreement | 70.9% | 71.3% | 66.8% |
| Cohen's kappa | 0.19 | 0.23 | 0.25 |
| Sensitivity | 98.4% | 98.8% | 98.3% |
| Specificity | 16.5% | 20.3% | 24.4% |
| INVALID verdicts | 0 | 0 | 3 |

| Degradation check | Value | Target |
|---|---|---|
| Real FP16 to NF4 gap | 9.17 points | |
| Gap seen by the judge | 5.00 points | |
| Gap error | -4.17 points | within 2 points: not met |
| Flipped problems marked INCORRECT | 50 / 236 (21.2%) | at least 70%: not met |

The judge gets the direction right (NF4 looks worse than FP16) but underestimates the gap by almost half and overestimates accuracy by 27 to 31 points. Phi labels nearly every response CORRECT, so it misses most wrong answers. Agreement with exact match includes the format failures, which the judge reasonably accepts when the number in the text is right.

### Judge comparison

After E5 we tried other judges to see whether the problem was the judge model or the setup. They were compared on a fixed sample of 100 responses (`fixed_sample_100.csv`), balanced at 50 exact-match correct and 50 incorrect across the three variants.

| Judge | Responses | Valid verdicts | Agreement | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|
| Phi-3.5-mini (original prompt) | 100 | 99 | 61.6% | 100% | 22.4% | 0.23 |
| GPT-OSS-120B (Groq) | 100 | 100 | 83.0% | 96.0% | 70.0% | 0.66 |
| Consensus (both must agree) | 100 | 74 | 79.7% | 100% | 42.3% | 0.49 |
| Cascade (Phi rejects, else GPT-OSS) | 100 | 100 | 83.0% | 96.0% | 70.0% | 0.66 |
| Qwen2.5-Math, 8-bit | 100 | 68 | 70.6% | 100% | 25.9% | 0.30 |
| Gemini 2.5 Flash | 10 | 10 | 70.0% | 100% | 40.0% | |
| Phi-3.5-mini with reasoning prompt | 10 | 9 | 66.7% | 100% | 25.0% | |
| DeepSeek reasoning model | 10 | 7 | 57.1% | 100% | 0% | |

- GPT-OSS-120B cut the false acceptances from 38 to 15 and added 2 false rejections.
- The cascade gave the same verdicts as GPT-OSS alone on all 100 and would have needed 89 API calls instead of 100. This saving is simulated from the saved verdicts; we did not time a real cascade.
- The 10-response runs are too small to say much. Gemini was stopped by the free API quota. For the smaller local models, some verdicts had to be parsed out of longer outputs after the fact.
- The 100-response sample was also used to choose GPT-OSS, so these numbers are not a held-out test.
- We only got GPT-OSS verdicts for 329 of the 3,957 responses before hitting API limits (`gpt_oss_followup_coverage.csv`), so there is no full-dataset E5 result for it.

### E6: error analysis

We took a random sample (seed 42) of 50 problems that FP16 solved and NF4 got wrong, and labeled the main error in each NF4 response with the categories from the proposal.

| Category | Count |
|---|---|
| Reasoning or logic (17 logic, 5 misread question) | 22 |
| Calculation | 9 |
| Copying or missing a condition | 9 |
| Format or extraction only (math was right) | 9 |
| Other or ambiguous | 1 |

31 of 50 (62%) are logic or calculation errors and 9 (18%) are format-only, which fits H3.

How each judge handled these cases:

| | Phi-3.5-mini | GPT-OSS-120B |
|---|---|---|
| Real math errors caught (out of 40) | 12 (30%) | 39 (97.5%) |
| Format-only cases accepted as correct (out of 9) | 9 | 9 |

For H5 we split the 40 math errors into responses that look reasonable overall but have one wrong step (27) and responses with a more basic setup error (12, plus 1 unclear). Phi missed 16 of the 27 (59%) and 11 of the 12 (92%). The plausible-looking ones make up 57% of Phi's misses but 68% of the sample, so the misses are not concentrated there and H5 is not supported.

The E6 labels were drafted with help from an AI assistant. We did not have time for the two independent human annotations planned in the proposal, so there is no interrater agreement and these results should be read as exploratory.

## Hypotheses from the proposal

| | Hypothesis | Outcome |
|---|---|---|
| H1 | 8-bit costs a few points and halves weight memory | Partly. The drop is 1.5 points and not significant. Weights shrink to 58%, not 50%. |
| H2 | 4-bit costs a lot, more on longer problems | Partly. The 9.2-point drop is supported and NF4 is worse in every step group. The step trend (odds ratio 1.20 per step) disappears once question length is controlled for, so more reasoning steps is not clearly the cause. |
| H3 | 4-bit errors are mostly logic or arithmetic, not format | Supported in the E6 sample (62% vs 18%). |
| H4 | The judge sees the right direction but scores higher and underestimates the gap | Supported. Gap seen as 5.0 vs 9.2 points; accuracy overestimated by 27 to 31 points. |
| H5 | Judge misses are mostly plausible solutions with one wrong step | Not supported. |
| H6 | 4-bit saves memory but is not faster | Supported. Both quantized variants are slower than FP16 on the T4. |

## Repository layout

```
.
├── LLM_Judge_Final_Submission.ipynb  # full notebook: E0 to E3 (GPU), then E4 to E6 and judge comparison (CPU)
├── LLM_Judge.ipynb                   # earlier notebook with only E0 to E3
├── requirements.txt
├── src/
│   ├── config.py             # model name, seed, token limit, batch size, dtype
│   ├── model_utils.py        # tokenizer and FP16 / 8-bit / NF4 loading
│   ├── generation_utils.py   # prompt, batched generation, resume helpers
│   ├── run_generation.py     # generation for one precision
│   ├── extract_answers.py    # strict answer extractor (run it to test it)
│   ├── grading.py            # exact-match grading
│   ├── analysis.py           # E1 and E2
│   ├── benchmark_latency.py  # E3
│   ├── analysis_e4.py        # E4
│   ├── judge.py              # E5 Phi-3.5-mini judge (resumable)
│   ├── analysis_e5.py        # E5 metrics
│   ├── analysis_e6.py        # E6 summary
│   ├── judge_gpt_oss.py      # GPT-OSS-120B judge through Groq
│   ├── hybrid_judge.py       # consensus and cascade routing
│   └── analysis_e7.py        # judge comparison metrics
├── data/
│   ├── gsm8k_clean.jsonl     # 1,319 problems
│   └── gsm8k_pilot100.jsonl
└── results/
    ├── pilot/                # E0
    ├── fp16/ int8/ nf4/      # full runs: responses, run metrics, graded files
    ├── e1_*.csv, flipped_ids.csv, e2_*.csv, e3_*.csv
    └── judge_final/          # E4, E5, E6 and the judge comparison
```

Some files in `results/judge_final/` are kept only as a record of how we picked the judge:

- `historical_*`: earlier judge candidates we tried and dropped (Phi and DeepSeek with long reasoning on 10 responses, Qwen2.5-Math in 8-bit on 100). Their scores are summarized in `judge_selection_history.csv`.
- `gemini_*`: a Gemini 2.5 Flash pilot that stopped at 48 of the planned 100 rows when the free API quota ran out.
- `gpt_oss_checkpoint_rows.csv`, `gpt_oss_followup_coverage.csv`: the GPT-OSS run on the fixed sample, and how far the follow-up run on the full set got before it stopped.

None of these are used for the main results.

## How to run

```bash
git clone https://github.com/Ramprasath-Meganathan/Evaluating-Quantized-LM-Using-LLM-Judge.git
cd Evaluating-Quantized-LM-Using-LLM-Judge
pip install -r requirements.txt
mkdir -p results/pilot results/fp16 results/int8 results/nf4
```

Generation and E3 need a CUDA GPU. Everything else runs on CPU from the saved files.

1. Build the dataset with the "Prepare the Dataset" cell in the notebook. It writes `data/gsm8k_clean.jsonl` and then `data/gsm8k_pilot100.jsonl`.

2. E0 pilot:
   ```bash
   python src/run_generation.py --precision fp16 \
     --input data/gsm8k_pilot100.jsonl \
     --output results/pilot/pilot100_fp16_results.jsonl \
     --metrics results/pilot/pilot100_fp16_metrics.csv
   python src/grading.py \
     --results results/pilot/pilot100_fp16_results.jsonl \
     --show-none --out results/pilot/pilot100_fp16_graded.csv
   ```

3. Full runs, one fresh process per precision (`fp16`, `int8`, `nf4`):
   ```bash
   python src/run_generation.py --precision fp16 \
     --input data/gsm8k_clean.jsonl \
     --output results/fp16/full_fp16_results.jsonl \
     --metrics results/fp16/full_fp16_gpu_metrics.csv
   python src/grading.py \
     --results results/fp16/full_fp16_results.jsonl \
     --out results/fp16/full_fp16_graded.csv
   ```
   Check that each results file has 1,319 lines before grading.

4. E1 and E2 (and the E3 medians): `python src/analysis.py` (options: `--bootstrap 10000 --seed 42 --threshold-points 3.0`). Run it after step 5 if you want `e3_median.csv`; it skips that part if the E3 files are missing.

5. E3, one process per precision:
   ```bash
   python src/benchmark_latency.py --precision fp16
   python src/benchmark_latency.py --precision int8
   python src/benchmark_latency.py --precision nf4
   ```

6. E4: `python src/analysis_e4.py`

7. E5. Judging needs a GPU; the metrics do not.
   ```bash
   python src/judge.py --output results/judge_final/phi_verdicts.jsonl
   python src/analysis_e5.py --input results/judge_final/phi_verdicts.jsonl
   ```

8. E6: `python src/analysis_e6.py --input results/judge_final/e6_preliminary_annotations.csv --output-dir results/judge_final`

9. The GPT-OSS runs and the judge comparison are in the last part of `LLM_Judge_Final_Submission.ipynb`. They need a Groq API key.

`analysis_e4.py` and `analysis_e5.py` write their CSVs to `results/`, while the copies we report are in `results/judge_final/`. The numbers are the same.

Re-running: `run_generation.py` and `judge.py` append to their output file and skip rows that are already there, so an interrupted run picks up where it stopped. To redo a run with different settings, use a new output file name. Failed generation batches go to `results/failed_batches.jsonl`, and a CUDA out-of-memory error stops the run.

## Output files

- Generation results (`.jsonl`, one row per problem): `problem_id`, `model`, `precision`, `question`, `response`, `output_tokens`, `truncated`, `batch_size`, `batch_time_seconds`, `gpu`, `max_new_tokens`, `seed`. `batch_time_seconds` is the time for the whole batch, repeated on every row, so don't sum it.
- Graded results (`.csv`): `problem_id`, `precision`, `prediction`, `reference`, `correct`, `has_answer`, `truncated`, `output_tokens`, `reasoning_step_count`, `response`.
- Judge verdicts (`.jsonl`): `problem_id`, `precision`, `judge_model`, `response_hash`, `verdict`, `raw_output`. The hash ties each verdict to the exact response it judged.

## Software

Versions from the Colab session: Python 3.13, torch 2.14.1+cu130, transformers 5.24.0, accelerate 1.16.0, bitsandbytes 0.50.2, datasets 4.8.5, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0. The GPT-OSS runs also use `groq` and `tqdm`.

## Limitations

- Weight-only quantization of one model on one benchmark and one GPU type. We did not look at activation or KV-cache quantization.
- LLM.int8() and NF4 are not the quantizers used by Li et al., and Qwen2.5 is not one of their models.
- The 100 pilot problems are part of the 1,319, and the prompt and extractor were tuned while looking at them.
- Accuracy also measures instruction following, because the strict extractor rejects a correct number written inside a sentence. E4 shows how much this matters.
- GSM8K has a few questionable labels. They affect all variants equally.
- The main judge is one small model. The better GPT-OSS results come from a 100-response sample that was also used to pick it.
- E6 labels are AI-assisted and were not independently annotated, so there is no agreement score.
- The decision thresholds (3-point practical drop, 2-point gap error, 70% detection) come from the proposal and were set in advance. The E0 pass criteria and the final prompt wording were chosen after seeing pilot results (see E0).

## Changes from the proposal

| Proposal | What we did | Why |
|---|---|---|
| Prompt in section 7.4 ("end your answer with Final answer: ⟨number⟩") | Reworded to ask for the number only, with no words or units | The pilot showed the model writing sentences after "Final answer:" (see E0) |
| E6: two independent human annotators, interrater agreement | One AI-assisted labeling pass, no agreement score | Time; reported as exploratory |
| E7 (optional): larger 4-bit model vs small FP16 per GB | Not run | Time and GPU budget; replaced by the judge comparison |
| E3: peak memory cross-checked with `nvidia-smi` | `torch.cuda.max_memory_allocated()` only | Not done during the benchmark runs |
| E3: medians with spread | Means ± sd in the main table, medians and ranges in `results/e3_median.csv` | Medians were added later from the saved raw timings |
| Single judge (Phi-3.5-mini) | Phi on all responses, plus GPT-OSS-120B and others on a 100-response sample | Phi failed the pre-set targets, so we checked whether a stronger judge would do better |

## Future work

- Run GPT-OSS-120B (or another strong open judge) on all 3,957 responses and repeat E5.
- Have both of us label the E6 sample independently and report agreement.
- Measure a real Phi-then-GPT-OSS cascade end to end, including cost and latency.
- Add GPTQ or AWQ at 4 bits and the larger-model memory comparison we dropped.

## Team

- Ram prasath Meganathan: model loading and quantization, generation pipeline, answer extraction and grading, E0 to E3 (accuracy statistics, reasoning-step analysis, memory and latency benchmark).
- Asneem Athar Shaik: E4 to E6, the Phi-3.5-mini judge, the other judge experiments and the final notebook.
- Both: reviewing results and writing the report.

## References

- S. Li et al. Evaluating Quantized Large Language Models. ICML 2024. arXiv:2402.18158. Code: https://github.com/thu-nics/qllm-eval
- K. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
- T. Dettmers et al. LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. arXiv:2208.07339, 2022.
- T. Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
- L. Zheng et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023.
- Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
- Qwen Team. Qwen2.5: A Party of Foundation Models. https://qwenlm.github.io/blog/qwen2.5-llm
- M. Abdin et al. Phi-3 Technical Report. arXiv:2404.14219, 2024.
- OpenAI. gpt-oss-120b model card, 2025.
- Hugging Face Transformers: https://github.com/huggingface/transformers
- bitsandbytes: https://github.com/bitsandbytes-foundation/bitsandbytes