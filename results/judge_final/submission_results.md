# E4 to E7 results

## What was run
E4 looks at output behavior for all 3,957 responses (1,319 per variant). E5 runs the Phi-3.5-mini judge (FP16) on all 3,957 responses. E6 is a random sample (seed 42) of 50 problems that FP16 got right and NF4 got wrong. The E6 labels were drafted with AI help. We did not do two independent annotations, so there is no interrater agreement.

## E5: Phi-3.5-mini on the full set
Phi marks almost everything as correct. Its accuracy estimates are 93.40% for FP16 (exact match 66.41%), 92.12% for 8-bit (64.90%) and 88.40% for NF4 (57.24%). The real FP16 to NF4 drop is 9.17 points, but Phi only sees 5.00 points, and it catches 50 of the 236 flipped problems (21.19%). It misses both targets we set in the proposal (gap error under 2 points, at least 70% detection). The exact numbers are in the phi_e5_*.csv files.

## Other local judges
We tried Phi with a reasoning prompt and a DeepSeek reasoning model on 10 responses, and Qwen2.5-Math in 8-bit on 100. We could get a usable verdict for 90%, 70% and 68% of responses respectively, and none of them was clearly better than plain Phi. The raw outputs are saved, and for some of them the verdict had to be parsed out of longer text afterwards.

## API judges
Gemini 2.5 Flash agreed with exact match on 7 of 10 responses and always returned a valid verdict. We could not run the full 100 because of the free API quota. GPT-OSS-120B through Groq is below.

## Judge comparison on the fixed 100-response sample
GPT-OSS-120B: 83.00% agreement, a valid verdict for all 100, 96.00% sensitivity, 70.00% specificity, kappa 0.66.
Phi: 61.62% agreement, 99 valid verdicts, 22.45% specificity.
GPT-OSS got 83 of 100 right against 61 for Phi. False acceptances went from 38 to 15, and false rejections went from 0 to 2.

The cascade (keep Phi's INCORRECT, otherwise ask GPT-OSS) gave the same verdict as GPT-OSS alone on all 100 and would have needed 89 API calls instead of 100. This is worked out from the saved verdicts, not from a real cascade run. The consensus judge (both must agree) left 26 responses without a verdict. These are different judge setups, so the comparison does not show the effect of model size by itself.

## E6 with GPT-OSS
We have GPT-OSS verdicts for all 50 E6 problems (see e6_selected_judge_detection.csv). For the full set we only got 329 of 3,957 verdicts before running out of API quota, so there is no full-set E5 result for GPT-OSS or the cascade. The 329 were chosen to cover E6 first, so they are not a random sample.

## Problems we ran into and limitations
- The Groq free tier limits stopped the full GPT-OSS run, and we could not get a paid tier in time. The T4 also does not have enough memory for large open judges.
- Exact match marks some correct answers wrong when the format is off (see E4).
- The 100-response sample is balanced between correct and incorrect and was also used to choose GPT-OSS, so it is not a held-out test.
- The cascade savings are calculated, not measured, and we did not measure its cost or speed.
- The E6 labels are preliminary until both of us label them independently.
- We used AI assistance to draft the E6 labels and for help with boilerplate code, organizing results and documentation.
- No new model runs were done for this part; everything here comes from saved outputs.

Next steps: run GPT-OSS on all responses, do the independent E6 labeling, test on held-out data, and time a real cascade.

<!-- E6_H5_ADDENDUM -->
## E6: H3 and H5
In the 50-problem sample there are 22 reasoning or logic errors, 9 calculation errors, 9 copying or missing-condition errors, 9 format or extraction errors and 1 unclear case. Logic and calculation together are 31 of 50 (62%), against 9 of 50 (18%) for format. So in this sample H3 holds.

For H5 we split the math errors into two groups: 27 where the solution looks reasonable overall but has one wrong step, and 12 where the setup itself is wrong. One case (problem 906) did not fit either. We left out the format-only cases and the unclear problem 93. Phi missed 16 of 27 (59.26%) in the first group and 11 of 12 (91.67%) in the second, plus the borderline case. The reasonable-looking errors are 16 of Phi's 28 misses (57.14%) but 27 of the 40 math errors (67.50%), so Phi's misses are not concentrated in them and H5 is not supported. GPT-OSS caught 39 of the 40 math errors (97.50%); the breakdown is in e6_h5_by_group.csv. This is a description of one small sample, not a validated result.

We did not get to the two independent human annotations because of time, so there is no interrater agreement. The H3 and H5 labels were drafted with AI help after the fact and are not independent ground truth.
