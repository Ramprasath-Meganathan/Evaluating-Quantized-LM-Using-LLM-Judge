# E4–E7 submission results

## Scope
E4 recomputed behavioral metrics for all 3,957 generated responses. The main E5 experiment uses Phi-3.5-mini FP16 for all 3,957 responses. E6 uses a fixed random sample of 50 FP16-correct/NF4-incorrect cases (seed 42); annotation status: AI-assisted exploratory review; independent human annotation skipped due to timeline; interrater agreement not measured.

## E5 full Phi baseline
The previously recorded Phi results overestimate exact-match accuracy (FP16 93.40% vs 66.41%, INT8 92.12% vs 64.90%, NF4 88.40% vs 57.24%). Actual FP16-to-NF4 degradation is 9.17 percentage points; Phi estimates 5.00 points and detects 50 of 236 flipped problems (21.19%). The proposed 2-point gap-error and 70% detection targets were not met. See the recomputed E5 CSVs for precise values.

## Alternative local judge experiments
Reasoning Phi and DeepSeek were evaluated on 10 responses; Qwen Math INT8 was evaluated on 100. The recovered verdict coverage was 90%, 70%, and 68% respectively. These exploratory configurations did not establish a reliable improvement. Original raw outputs and post-hoc recovery summaries are retained where available.

## Hosted API experiments
Gemini 2.5 Flash achieved 70% agreement and 100% verdict coverage on the initial 10-case pilot. The full 100-case extension was limited by API quota. GPT-OSS-120B through Groq is evaluated below.

## E7 fixed balanced 100-response pilot
GPT-OSS-120B achieved 83.00% agreement, 100.00% coverage, 96.00% sensitivity, 70.00% specificity and kappa 0.6600. Phi achieved 61.62% agreement, 99.00% coverage and 22.45% specificity. GPT-OSS correctly classified 83/100 versus 61/100 for Phi. False positives decreased from 38 to 15, while false negatives increased from 0 to 2.
The proposed cascade reproduced standalone GPT-OSS verdicts on 100/100 and would require 89/100 cloud calls (simulated). Consensus left 26 unresolved. This compares judge configurations, not the causal effect of model size.

## E6 and GPT-OSS follow-up
GPT-OSS verdicts available for 50/50 E6 examples. See e6_selected_judge_detection.csv when all 50 verdicts are present. Full follow-up checkpoint: 329/3957 saved. Full GPT-OSS/hybrid E5 metrics are not established. The partial checkpoint prioritizes E6 and is not a representative sample.

## Challenges, disclosures and future work
Hosted API quotas and unavailable paid-tier upgrades at the time of the experiment limited the full GPT-OSS follow-up; available local GPU memory constrained use of large open-weight models. Exact-match grading may penalize mathematically correct answers with formatting failures. The fixed 100-response pilot is balanced by exact-match labels and was used for model selection, not independent held-out validation. Cascade API savings are simulated; total compute cost and latency are not established. E6 labels remain preliminary unless independently validated. AI assistance was used for E6 draft annotations and for coding, organization and documentation support in this workflow; independent human verification and the actual extent of AI use must be disclosed accurately in the submission. The smaller model pilots used post-hoc verdict parsing, which is distinct from the original format adherence. No new inference was performed by this submission continuation. Future work: full GPT-OSS evaluation, independent E6 annotation and held-out validation, and an end-to-end cascade benchmark.

<!-- E6_H5_ADDENDUM -->
## E6 — H3 and H5 exploratory conclusions
The fixed sample contains 22 reasoning/logic errors, 9 calculation errors, 9 copying/missing-condition errors, 9 formatting/extraction errors, and 1 ambiguous case. Reasoning/logic and calculation account for 31/50 (62%), versus 9/50 (18%) formatting/extraction. This descriptively supports H3 within this selected flipped-case sample.

H5 was examined using an AI-assisted post-hoc rubric: 27 mathematical errors had a plausible overall derivation with a local wrong step, 12 had a more fundamental setup error, and 1 was unclear (problem 906). Formatting-only and the previously ambiguous case 93 were excluded from this comparison. Phi missed 16/27 (59.26%) plausible-derivation errors and 11/12 (91.67%) other mathematical errors; it also missed the one borderline case. Although plausible-derivation cases account for 16/28 (57.14%) of Phi's misses, they make up 27/40 (67.50%) of the mathematical-error sample. Thus the misses are not disproportionately concentrated in plausible derivations under this rubric, and H5 is not clearly supported. GPT-OSS detected 39/40 (97.50%) of the preliminary mathematical errors; see e6_h5_by_group.csv for its subgroup results. These are descriptive results, not causal or independently validated findings.

Independent human annotation was skipped because of the project timeline; interrater agreement was not measured. H3 and H5 annotations are AI-assisted and post-hoc, not independent human ground truth. The analysis is complete within the reduced submission scope, while the original independent-review requirement remains unmet.
