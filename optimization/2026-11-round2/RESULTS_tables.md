# Auto-generated round-2 tables (analyze_round2.py)

### Library-size curve (Llama-3.1-8B, CASS v2 operator, k=4)

m = number of library tasks in the dictionary (random subsets, subset seeds 0/1/2, each with demo seeds 20/21/22). m=31 (LOTO32) / m=32 (Novel15) = existing E1 run, single full library. acc = task mean over seeds, mean over tasks, then mean over subsets (± = SD across the 3 subset means). Gain = CASS v2 − z-only, per task averaged over subsets × seeds, paired task bootstrap (50,000). |S| = mean support size, rho = mean relative coding residual ||z − D c|| / ||z||.

| suite | m | CASS v2 prefix | z-only prefix | CASS v2 literal | gain v2 − z-only (CI, p) | literal gain (CI, p) | mean abs(S) | mean rho | n tasks |
|---|---|---|---|---|---|---|---|---|---|
| loto | 4 | 0.571 ± 0.009 | 0.570 ± 0.013 | 0.531 | +0.001 [-0.004, +0.007] p=0.694 (n=32) | +0.003 [-0.000, +0.007] p=0.101 (n=32) | 4.00 | 0.788 | 32 |
| loto | 8 | 0.570 ± 0.005 | 0.566 ± 0.003 | 0.532 | +0.004 [-0.001, +0.008] p=0.110 (n=32) | +0.006 [+0.001, +0.010] p=0.009 (n=32) | 4.27 | 0.727 | 32 |
| loto | 16 | 0.569 ± 0.004 | 0.561 ± 0.006 | 0.528 | +0.009 [-0.000, +0.017] p=0.061 (n=32) | +0.012 [+0.007, +0.018] p=0.000 (n=32) | 4.20 | 0.645 | 32 |
| loto | 24 | 0.573 ± 0.001 | 0.562 ± 0.004 | 0.534 | +0.010 [-0.000, +0.021] p=0.054 (n=32) | +0.016 [+0.009, +0.024] p=0.000 (n=32) | 4.27 | 0.616 | 32 |
| loto | 31 | 0.575 | 0.563 | 0.536 | +0.012 [-0.000, +0.024] p=0.058 (n=32) | +0.017 [+0.008, +0.026] p=0.000 (n=32) | 4.28 | 0.593 | 32 |
| novel | 4 | 0.621 ± 0.030 | 0.616 ± 0.032 | 0.595 | +0.005 [+0.001, +0.010] p=0.024 (n=15) | +0.009 [+0.004, +0.015] p=0.000 (n=15) | 4.00 | 0.826 | 15 |
| novel | 8 | 0.625 ± 0.013 | 0.611 ± 0.016 | 0.617 | +0.014 [+0.006, +0.023] p=0.000 (n=15) | +0.015 [+0.007, +0.023] p=0.000 (n=15) | 4.33 | 0.813 | 15 |
| novel | 16 | 0.647 ± 0.005 | 0.628 ± 0.003 | 0.639 | +0.019 [+0.004, +0.039] p=0.004 (n=15) | +0.019 [+0.004, +0.039] p=0.004 (n=15) | 4.23 | 0.780 | 15 |
| novel | 24 | 0.660 ± 0.011 | 0.636 ± 0.017 | 0.647 | +0.024 [+0.008, +0.045] p=0.000 (n=15) | +0.025 [+0.008, +0.047] p=0.000 (n=15) | 4.05 | 0.763 | 15 |
| novel | 32 | 0.655 | 0.629 | 0.646 | +0.026 [+0.006, +0.051] p=0.003 (n=15) | +0.028 [+0.007, +0.055] p=0.001 (n=15) | 4.24 | 0.743 | 15 |

### Cross-model table (unified plain-prompt v2 recipe, k=4, seeds 20/21/22)

Rows for llama31-8b and qwen3-4b are the existing 2026-11-v2 numbers (recomputed here); qwen3-8b and llama32-3b-it are new. rho_t = acc_t(CASS v2) / acc_t(oracle) over tasks with oracle >= 0.1.

| model | layers | suite | zero | ICL-1 | ICL-4 | z-only | CASS v2 | oracle | oracle − zero (CI) | median rho v2 (n) | frac rho>=0.6 | dictionary gain v2 − z-only (CI, p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama31-8b | [12, 16] | loto32 | 0.054 | 0.553 | 0.726 | 0.564 | 0.576 | 0.655 | +0.602 [+0.497, +0.699] p=0.000 (n=32) | 0.943 (30) | 0.933 | +0.012 [+0.001, +0.024] p=0.039 (n=32) |
| llama31-8b | [12, 16] | loto20 | 0.070 | 0.479 | 0.646 | 0.487 | 0.502 | 0.592 | +0.522 [+0.388, +0.650] p=0.000 (n=20) | 0.968 (19) | 0.895 | +0.015 [+0.000, +0.030] p=0.048 (n=20) |
| llama31-8b | [12, 16] | novel15 | 0.049 | 0.616 | 0.848 | 0.629 | 0.655 | 0.671 | +0.621 [+0.452, +0.774] p=0.000 (n=15) | 0.966 (13) | 1.000 | +0.026 [+0.006, +0.053] p=0.005 (n=15) |
| llama31-8b | [12, 16] | compound10 | 0.000 | 0.305 | 0.557 | 0.454 | 0.469 | 0.534 | +0.534 [+0.306, +0.755] p=0.000 (n=10) | 0.920 (7) | 0.714 | +0.015 [+0.004, +0.027] p=0.006 (n=10) |
| qwen3-4b | [17, 23] | loto32 | 0.026 | 0.490 | 0.648 | 0.375 | 0.376 | 0.405 | +0.379 [+0.300, +0.456] p=0.000 (n=32) | 0.995 (28) | 0.893 | +0.002 [-0.011, +0.015] p=0.825 (n=32) |
| qwen3-4b | [17, 23] | loto20 | 0.031 | 0.428 | 0.568 | 0.334 | 0.336 | 0.344 | +0.313 [+0.217, +0.413] p=0.000 (n=20) | 1.047 (17) | 0.882 | +0.003 [-0.008, +0.015] p=0.670 (n=20) |
| qwen3-4b | [17, 23] | novel15 | 0.026 | 0.576 | 0.789 | 0.276 | 0.270 | 0.353 | +0.328 [+0.200, +0.467] p=0.000 (n=15) | 0.710 (13) | 0.692 | -0.006 [-0.021, +0.006] p=0.396 (n=15) |
| qwen3-4b | [17, 23] | compound10 | 0.000 | 0.288 | 0.520 | 0.293 | 0.287 | 0.329 | +0.329 [+0.150, +0.523] p=0.000 (n=10) | 0.871 (7) | 0.714 | -0.005 [-0.018, +0.008] p=0.441 (n=10) |
| qwen3-8b | [19, 23] | loto32 | 0.018 | 0.519 | 0.681 | 0.428 | 0.436 | 0.416 | +0.399 [+0.295, +0.500] p=0.000 (n=32) | 1.000 (24) | 1.000 | +0.008 [-0.008, +0.024] p=0.346 (n=32) |
| qwen3-8b | [19, 23] | loto20 | 0.022 | 0.471 | 0.618 | 0.354 | 0.367 | 0.351 | +0.329 [+0.212, +0.449] p=0.000 (n=20) | 1.005 (14) | 1.000 | +0.013 [-0.008, +0.036] p=0.225 (n=20) |
| qwen3-8b | [19, 23] | novel15 | 0.012 | 0.637 | 0.796 | 0.376 | 0.377 | 0.399 | +0.387 [+0.273, +0.506] p=0.000 (n=15) | 0.917 (14) | 0.786 | +0.001 [-0.007, +0.008] p=0.832 (n=15) |
| qwen3-8b | [19, 23] | compound10 | 0.000 | 0.222 | 0.532 | 0.243 | 0.232 | 0.339 | +0.339 [+0.192, +0.485] p=0.000 (n=10) | 0.696 (7) | 0.714 | -0.011 [-0.032, +0.010] p=0.303 (n=10) |
| llama32-3b-it | [5, 13] | loto32 | 0.072 | 0.510 | 0.658 | 0.386 | 0.381 | 0.431 | +0.359 [+0.272, +0.450] p=0.000 (n=32) | 0.912 (29) | 0.897 | -0.005 [-0.015, +0.005] p=0.282 (n=32) |
| llama32-3b-it | [5, 13] | loto20 | 0.082 | 0.446 | 0.567 | 0.319 | 0.315 | 0.371 | +0.289 [+0.198, +0.388] p=0.000 (n=20) | 0.866 (18) | 0.833 | -0.004 [-0.010, +0.001] p=0.125 (n=20) |
| llama32-3b-it | [5, 13] | novel15 | 0.034 | 0.475 | 0.762 | 0.303 | 0.306 | 0.415 | +0.381 [+0.256, +0.510] p=0.000 (n=15) | 0.691 (13) | 0.538 | +0.002 [-0.006, +0.012] p=0.669 (n=15) |
| llama32-3b-it | [5, 13] | compound10 | 0.000 | 0.293 | 0.545 | 0.169 | 0.153 | 0.156 | +0.156 [+0.066, +0.255] p=0.000 (n=10) | 0.898 (5) | 1.000 | -0.015 [-0.033, -0.002] p=0.009 (n=10) |

### Correction gain on high-headroom LOTO tasks

Select when oracle minus z-only exceeds 0.1 on one seed. Average correction gains on the other two seeds, rotate all three selection seeds, and average qualifying folds within each model/task pair. The Llama-3.1 comparison uses both rerun arms. The pooled interval resamples task identities across models.

| Model | Eligible pairs | Mean gain | 95% CI |
|---|---:|---:|---|
| llama31-8b | 17 | +0.0121 | [-0.0083, +0.0318] |
| qwen3-4b | 11 | +0.0236 | [-0.0006, +0.0485] |
| qwen3-8b | 11 | +0.0370 | [+0.0117, +0.0648] |
| llama32-3b-it | 13 | -0.0082 | [-0.0238, +0.0118] |
| Pooled (27 distinct tasks) | 52 | +0.0147 | [-0.0016, +0.0296] |

Layer-pair scans (oracle injection on antonym / country-capital / english-french few-shot pools):

- qwen3-8b: candidates [7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31], selected [19, 23]; top-3 pairs 19-23 (0.599), 19-25 (0.531), 17-23 (0.492)
- llama32-3b-it: candidates [5, 7, 9, 11, 13, 15, 17, 19, 21, 23], selected [5, 13]; top-3 pairs 5-13 (0.642), 11-15 (0.628), 13-15 (0.621)

### Multi-token-answer probe (Llama-3.1-8B, frozen 32-skill dictionary, k=4, max_new_tokens 24)

full = whitespace-normalised first line equals the target (full-answer exact match = literal-line); words = punctuation-stripped word sequence of the first line equals the target; prefix = submitted first-words metric; F1 = word-level token F1 of the first line. Case-sensitive only for mt-title-case. Task mean over seeds 20/21/22.

**full**

| task | zero | icl1 | icl4 | zonly | v2 | oracle | oracle_additive |
|---|---|---|---|---|---|---|---|
| mt-capital-continent | 0.000 | 0.917 | 0.903 | 0.000 | 0.000 | 0.000 | 0.000 |
| mt-english-french-pair | 0.000 | 0.507 | 0.553 | 0.300 | 0.313 | 0.333 | 0.360 |
| mt-past-sentence | 0.000 | 0.513 | 0.920 | 0.000 | 0.000 | 0.040 | 0.060 |
| mt-reverse-words | 0.000 | 0.633 | 0.767 | 0.160 | 0.167 | 0.153 | 0.160 |
| mt-synonym-antonym | 0.000 | 0.033 | 0.187 | 0.000 | 0.000 | 0.000 | 0.000 |
| mt-title-case | 0.000 | 0.973 | 1.000 | 0.153 | 0.167 | 0.120 | 0.120 |
| **mean (n=6)** | 0.000 | 0.596 | 0.722 | 0.102 | 0.108 | 0.108 | 0.117 |

**f1**

| task | zero | icl1 | icl4 | zonly | v2 | oracle | oracle_additive |
|---|---|---|---|---|---|---|---|
| mt-capital-continent | 0.070 | 0.966 | 0.967 | 0.517 | 0.527 | 0.579 | 0.596 |
| mt-english-french-pair | 0.000 | 0.824 | 0.839 | 0.676 | 0.682 | 0.690 | 0.699 |
| mt-past-sentence | 0.553 | 0.860 | 0.980 | 0.730 | 0.729 | 0.698 | 0.700 |
| mt-reverse-words | 0.410 | 0.988 | 1.000 | 0.843 | 0.841 | 0.798 | 0.733 |
| mt-synonym-antonym | 0.240 | 0.391 | 0.494 | 0.235 | 0.233 | 0.307 | 0.283 |
| mt-title-case | 0.009 | 0.998 | 1.000 | 0.339 | 0.347 | 0.309 | 0.300 |
| **mean (n=6)** | 0.214 | 0.838 | 0.880 | 0.557 | 0.560 | 0.564 | 0.552 |

**prefix**

| task | zero | icl1 | icl4 | zonly | v2 | oracle | oracle_additive |
|---|---|---|---|---|---|---|---|
| mt-capital-continent | 0.000 | 0.917 | 0.903 | 0.000 | 0.000 | 0.000 | 0.000 |
| mt-english-french-pair | 0.000 | 0.507 | 0.553 | 0.300 | 0.313 | 0.333 | 0.360 |
| mt-past-sentence | 0.000 | 0.513 | 0.920 | 0.000 | 0.000 | 0.040 | 0.060 |
| mt-reverse-words | 0.000 | 0.633 | 0.767 | 0.173 | 0.180 | 0.160 | 0.180 |
| mt-synonym-antonym | 0.000 | 0.033 | 0.187 | 0.000 | 0.000 | 0.000 | 0.000 |
| mt-title-case | 0.000 | 0.973 | 1.000 | 0.187 | 0.193 | 0.140 | 0.140 |
| **mean (n=6)** | 0.000 | 0.596 | 0.722 | 0.110 | 0.114 | 0.112 | 0.123 |

| paired (task bootstrap) | full | F1 |
|---|---|---|
| v2 − zonly | +0.006 [+0.001, +0.010] p=0.031 (n=6) | +0.003 [-0.001, +0.007] p=0.162 (n=6) |
| v2 − zero | +0.108 [+0.028, +0.212] p=0.031 (n=6) | +0.346 [+0.169, +0.518] p=0.000 (n=6) |
| v2 − icl1 | -0.488 [-0.738, -0.239] p=0.000 (n=6) | -0.278 [-0.449, -0.142] p=0.000 (n=6) |
| v2 − icl4 | -0.614 [-0.846, -0.372] p=0.000 (n=6) | -0.320 [-0.470, -0.192] p=0.000 (n=6) |
| oracle − v2 | +0.000 [-0.022, +0.021] p=0.937 (n=6) | +0.004 [-0.031, +0.041] p=0.879 (n=6) |

Clean termination under prefill-only injection: P(full | prefix) = fraction of first-words-correct answers whose first line contains nothing beyond the target.

| method | P(full given prefix) | prefix | full |
|---|---|---|---|
| zero | — | 0.000 | 0.000 |
| icl1 | 1.000 | 0.596 | 0.596 |
| icl4 | 1.000 | 0.722 | 0.722 |
| zonly | 0.929 | 0.110 | 0.102 |
| v2 | 0.942 | 0.114 | 0.108 |
| oracle | 0.960 | 0.112 | 0.108 |
| oracle_additive | 0.946 | 0.123 | 0.117 |

CASS v2 coding residual on probe tasks: mean 0.759, mean support 3.67.

