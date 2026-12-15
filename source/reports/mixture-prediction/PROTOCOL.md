# Fixed-mixture prediction and source intervention

Local prospective protocol, fixed before the first new fit on 2026-11-27. The equal-weight .95 pilot and the original source-tag follow-up were already known. This is an internal timestamped protocol, not a public preregistration.

All five original seeds (11, 22, 33, 44, 55) train for exactly 600 updates from the matched original TinyDenoiser initialization. AdamW, zero weight decay, original cosine schedule and .002 initial LR. Each update processes all 32 A and 32 B contexts with their exact within-view probabilities. Only the loss coefficients and the generator reliability vary. Endpoint only. No choice of successful seeds or training budgets.

| condition | A loss weight | A reliability | B reliability | pooled reliability |
|---|---:|---:|---:|---:|
| low | .25 | .95 | .25 | .425 |
| reference | .5 | .95 | .25 | .60 |
| high | .75 | .95 | .25 | .775 |
| matched | .70 | .75 | .25 | .60 |

Run the shared model in all four conditions. In reference and matched also train semantic and positional tag models from the same base with zero-initialized embeddings at step zero. The positional tag is a capacity/slot control. Compute the pooled and true posterior before training by exact enumeration. Under the source-blind account the low/reference/high A and B excess CEs are approximately .38966/.03556, .22050/.13789, .08858/.36754 respectively. The matched cell has the same predicted probabilities as reference at every identical input but different true A posteriors and Bayes risk.

Primary contrast: same-seed reference versus matched mean total variation (TV, half of the L1 distance) on identical A inputs, uniformly weighted across contexts. The comparison on B is a negative control; the full oracle B distribution is identical. Let D be the analytic reference/matched full-oracle A distance. In at least 4/5 seeds jointly require (i) shared A TV <= 0.20 D, (ii) semantic A TV >= 0.50 D and greater than positional A TV, (iii) semantic B TV <= 0.20 D, (iv) semantic tags strictly reduce both view risks relative to shared in both environments. Use the same cutoff on the shared B distance. If the joint gate fails, do not run a data-policy validation based on this premise; report the discrepant cells. These are practical screens, not significance tests. Report all seeds, control distances and per-view risk errors.

Secondary prediction: for each of the four shared conditions count seeds within .01 nat of both pooled-oracle risks. Report all deviations, including seed escapes. No additional tuning following a failure. The second-stage data-policy study, if the primary gate passes, must lock its independent diagnostic, policies, holdouts and analysis before any policy fits. A positive small-model result alone does not establish transfer to real documents.
