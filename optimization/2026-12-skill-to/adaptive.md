# Choosing an attention update from four examples

[Run the saved-score analysis](adaptive_report.py) or [fit an operator](steer.py) to a new task. The method transfers the task-level calibration idea from CASS to attention outputs. It uses a shared library mean and operates across 32 blocks. It does not need the CASS sparse solver at serving time. The original CASS results remain a separate experiment.

## Results on the 45 targets

In six demonstration draws, the adaptive method averaged **68.05%**. The mean exceeded both the original TO adaptation and the previous fixed correction in every draw. The paired gain over TO was **3.16 points [1.28, 5.33]**, with 27 task means higher, five unchanged and 13 lower. On the full first-line metric, the gain was 2.90 points [1.11, 4.97].

| Method | LOTO20 | Novel15 | Compound10 | All 45 |
|---|---:|---:|---:|---:|
| Four-example TO | 0.5816 | 0.8117 | 0.5393 | 0.6489 |
| Previous fixed correction | 0.6016 | 0.8327 | 0.5441 | 0.6658 |
| All orders, given answers | 0.5726 | 0.8140 | 0.5457 | 0.6471 |
| All orders, fixed correction | 0.5971 | 0.8346 | 0.5519 | 0.6662 |
| Adaptive, identity reference | 0.6139 | 0.8276 | 0.5670 | 0.6747 |
| Adaptive, library reference | 0.6243 | 0.8298 | 0.5690 | 0.6805 |

The extra orders alone yielded little change. Holding the all-order estimator fixed, calibration improved over the fixed 0.2 correction by 1.43 points [0.34, 2.66]. Relative to the independently calibrated identity reference, the increment was 0.58 points [−0.49, 1.59]. This supports the overall procedure while leaving the marginal benefit of the reference uncertain. The library mean is uniform. This comparison does not test sparse skill recovery.

On the 12 [additional application tasks](adaptive_apps.csv), the six mapping accuracies averaged 0.6078 compared with 0.5778 for TO. Classification accuracy averaged 0.7622 compared with 0.7656. Entity token F1 averaged 0.7083 compared with 0.6900. The fixed correction reached 0.7268 on the entity tasks. These comparisons use three draws per task, with each task group reported separately.

## How the four examples determine the update

1. Use each example as the last query and show the other three in all six orders. Each of the 24 teacher-forced sequences uses only the four given input/output pairs. For each layer and attention head, split the attention between demonstration positions and the remaining positions. Average the multiplier on the remaining positions and the value contribution from the demonstrations. Store one pair for each fixed template slot, one for content and one for answer tokens. The attention sink is excluded from the demonstration prefix.
2. Use the average three-shot operator M of the known tasks. Exclude the target for a leave-one-task-out evaluation. If T is the estimated operator, each role receives an update T + g (T − M), with attention multipliers clipped to [0, 1]. Both T and M include a multiplier and a value vector. A gain of zero keeps T unchanged. The skip setting restores the identity for that role.
3. Hold out one input/output pair at a time. Each of the other three inputs becomes a query with the two remaining examples in both orders. This gives six contexts per fold. Estimate the operator only from these six. Score the omitted answer by teacher forcing on its bare query. Average token loss within the answer, then average across the four folds. The configuration minimizing this loss applies to T estimated from all four pairs. The same configuration serves every test input.
4. To isolate the historical reference, repeat the full selection process with the identity operator in place of M. This gives a separately calibrated baseline at the same example budget. Both procedures operate without weight updates.

The 12 [candidate configurations](adaptive.py) cover uniform gains, role-specific gains and skipping some positions. The [development plan](adaptive_plan.json) chooses among the full grid, a five-gain subset and the full grid with a 0.04 loss preference for the fixed gentle update. Both full-grid choices gave the same development accuracy. The unpenalized rule was first in the predefined tie order.

## Which scores to compare

| Column | Intervention |
|---|---|
| to | Four leave-one-out prompts, one order each, model-generated answers, original replay parameters |
| previous | Same extraction with the fixed uniform reference correction at gain 0.2 |
| gold | Use the given example answers and the batched attention estimator, one order per query |
| ordered | Average all 24 orders with the given example answers |
| centered, simple | Apply gain 0.2 to the ordered estimate, using M or the identity as reference |
| fixed/context | Global schedule selected on the development tasks, gains 0.5 for template, 0.15 for content and 0 for output |
| feature/reliable | Amplify deviations that vary little across the 24 orders relative to their squared magnitude |
| task/all | Choose a configuration per task by four-fold scoring with M |
| nodict/all | Independently choose a configuration by four-fold scoring with the identity reference |

The gold comparison changes both the answer source and the implementation of the extractor. The two ordered estimators use the same extraction code. Each row of the numerical snapshots concerns one task and demonstration draw. For the pooled analysis, average all six draws within each task before the paired bootstrap. The 45 tasks were used in earlier comparisons. The results are exploratory. New draws vary the examples while leaving task definitions and evaluation queries fixed.

## Run on a new task

Use the model and library setup from [the initial experiments](README.md). The JSON format is illustrated by [example.json](example.json). From the project root, the following example excludes country-capital when constructing the reference. It therefore requires the per-task tensors from bank.py. For a task outside the 32-task library, omit --exclude and use the full mean in reference.pt or rebuild the mean from the individual tensors. Keep saved operators private if the source examples are confidential.

```bash
s=optimization/2026-12-skill-to
python "$s/steer.py" --examples "$s/example.json" --exclude country-capital \
    --query Canada --query Brazil --save "$s/capitals.pt"
python "$s/steer.py" --load "$s/capitals.pt" --query Germany
```

The saved state holds the selected operator, the model key and the chosen schedule. Inference uses a bare Q/A prompt. The implementation carries all 32 layers of attention intervention during the prompt and, depending on the selected configuration, during decoding. Setup includes the scoring of the candidate configurations. The input-token count alone does not determine end-to-end latency.

## Verify the experiments

The numerical reports run with NumPy and pandas. For the raw-ledger audit, first complete the initial experiments, including the application run. Rebuild in a fresh copy with the generated score CSVs and plans moved aside. Use the same package versions as in [the baseline setup](../2026-12-baselines/README.md).

```bash
s=optimization/2026-12-skill-to
python "$s/adaptive_report.py"
python "$s/adaptive_apps.py"

# From the model, four-example caches and the library
python "$s/ordered.py" dev test fresh
python "$s/adaptive.py" dev test fresh
python "$s/adaptive_apps.py" --run
python "$s/adaptive_report.py" --verify "$s"
python "$s/adaptive_apps.py" --verify "$s"
python "$s/test_adaptive.py"
python "$s/prefix_check.py"
python "$s/reuse_check.py" --run
```

[ordered.py](ordered.py) uses eager attention to read the attention probabilities and cached values. Right padding preserves the positions of the unpadded tokens. It aggregates within query roles before averaging across orders. [test_adaptive.py](test_adaptive.py) uses a tiny untrained model on CPU and the local tokenizer to check the batched estimator against the upstream extraction code, change each omitted pair in turn, compare joint and separate held-out scoring, and validate the causal prefix shortcut.

## Optional prefix reuse

If the full order is (a, b, c, d), the hidden states at the end of the answer to c depend only on (a, b, c). They can supply the reduced operator for the fold omitting d. The --reuse-prefixes mode first checks token IDs for every prefix. When an answer token merges with the following separator and alignment fails, the implementation uses separate contexts for the whole task. The reported accuracy runs use separate contexts throughout.

Among 270 task and draw combinations, 264 pass the exact token check. [Token counts](prefix_counts.json) show a reduction from 477,288 to 278,208 unpadded extraction tokens. The accounting excludes the candidate scoring stage, generation, padding and offline library construction.

Use separate contexts for reproducing the default method. On the 8B checkpoint, the [reuse audit](reuse_audit.json) checked all 45 tasks at seeds 20 and 61. The full operator matched exactly, but some reduced operators differed. The resulting configuration matched in 74 of 90 cells. On the first four queries per cell, 307 of 360 raw generations matched exactly. The shortcut remains experimental.
