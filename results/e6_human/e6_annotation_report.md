# E6: Error Analysis and Annotation Agreement

## Methodology

A sample of 50 problems was selected from cases where FP16
was correct and NF4 was incorrect according to exact-match
grading, using random seed 42.

One human annotator and one AI annotator classified the
responses. The AI annotations were subsequently reviewed
by AI, not independently verified by a second human.

The human annotations are used as the primary evidence,
while AI annotations provide supplementary comparison.

## Annotation Agreement

| Criterion | Agreement | Cohen's Kappa |
|---|---:|---:|
| Detailed error categories | 74% | 0.6809 |
| Proposal error categories | 92% | 0.8880 |
| Mathematical correctness | 96% | 0.8753 |
| Formatting failure | 98% | 0.9515 |

## Human Error Distribution

| Error category | Count | Percentage |
|---|---:|---:|
| Reasoning and logic | 21 | 42% |
| Missing conditions | 10 | 20% |
| Calculation | 9 | 18% |
| Formatting and extraction | 9 | 18% |
| Other | 1 | 2% |

## H3 Conclusion

H3 is supported within the sampled cases.
Reasoning, calculation, and missing-condition errors
account for 80% of the sample, compared with 18%
for formatting and extraction failures.

## H5 Analysis

Of the 41 responses classified as mathematically incorrect
by the human annotator, the Phi judge:

- Detected 13 errors (31.71%).
- Missed 28 errors (68.29%).
- Produced no invalid verdicts.

The judge accepted all nine formatting/extraction cases.

These results demonstrate weak mathematical error detection.
However, the specific H5 claim concerning plausible
derivations with incorrect steps remains inconclusive
without separate annotations of derivation plausibility.

## Limitations

- Only 50 flipped problems were examined.
- The original proposal specified two independent human
  annotators. This analysis instead compares one human
  annotator with one AI annotator.
- Broader error-category mapping was applied after
  inspecting detailed-category disagreements.
- Agreement statistics are exploratory human-AI agreement
  measures, not independent human-human agreement.