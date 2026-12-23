# Calibrating CASS with the four demonstrations

The default `auto` rule chooses one update per task before serving queries. It scores the
four examples in turn, rebuilding the signature and sparse code from the other three.
The [selection protocol](adaptive-protocol.md) compares 12 settings, including the
original `cass` update. The serving path uses the winning setting on all four examples.
It never switches to in-context learning.

| Model | Fixed CASS | Auto | Auto minus fixed, points [95% CI] | Auto minus calibrated z-only, points [95% CI] |
|:--|--:|--:|--:|--:|
| [Llama-3.1-8B-Instruct](llama31-8b-auto.csv) | 0.5675 | 0.5831 | +1.57 [0.12, 3.04] | +2.88 [1.36, 4.51] |
| [Qwen2.5-7B](qwen25-base-auto.csv) | 0.4166 | 0.4620 | +4.54 [2.36, 6.98] | +0.52 [−0.02, 1.09] |
| [Mistral-7B-Instruct-v0.3](mistral-it-auto.csv) | 0.3696 | 0.4703 | +10.07 [6.43, 14.15] | +1.43 [0.60, 2.36] |

These are paired comparisons on the same 45 non-development tasks and queries with
demonstration seeds 51–53. With the three checkpoints weighted equally, accuracy rose
from 45.12% to 50.51%. The independent z-only selection reached 48.90%.
It searches over gain and restoration while keeping the dictionary's norm scaling.
All intervals average seeds first and use 50,000 shared task draws.

Restoring the shared coordinate alone added 2.36 points [0.90, 3.85] on average.
Selecting the full update added another 3.03 [1.96, 4.23] over that fixed option.
The [earlier test](heldout.json) on seeds 41–43 found a mean change of −0.55 points
for a fixed reference change alone. We keep that change as an option in the search.

The [development experiment](protocol.md) compares six updates to the steering operator under the same four-example budget. All use the same task signatures, skill supports and pretrained weights. The experiment changes the hidden states at the last prompt token only.

## Reference change

Let $b=h+1.5d$, where $d$ is the target demonstration direction with dictionary norm scaling. Let $P$ project onto the selected skill span, and let $a$ denote the alignment gate including the model-specific multiplier. The paper's original contextual update is $b+aP(\mu^+-b)$. The selected variant replaces the reference state with

$$
\tilde{\mu}^+ = \mu^+ - \mu^\Delta + d.
$$

Here $\mu^\Delta$ is the weighted, deshared contrast of the selected library tasks. Their prompted average $\mu^+$ contains an offset from the source tasks. Replacing that offset with $d$ keeps the contextual reference and moves its task-specific component toward the new demonstrations. The change to the original output at a fixed layer input is exactly $aP(d-\mu^\Delta)$. The directions outside the selected span and the contraction factor for fixed task parameters are unchanged. The reference is set once per task. No additional demonstrations or model calls are needed.

An additional control, `restore`, applies the same update and then replaces the coordinate on the removed shared direction with the mean prompted coordinate measured on the four examples. It leaves mining and retrieval unchanged. This control can change the component outside the skill span.

## Use on a new query

Use [the setup instructions](../2026-12-cycle2/README.md) to obtain a mined library. From the repository root, run

```bash
python scripts/27_contextual_steer.py --model llama31-8b --variant auto \
  --task country-capital --query France --query Japan --query Italy
```

The command removes the named library task before building the shared direction. For your own task replace `--task country-capital` with `--examples examples.json`, a list of four input/output pairs. Use `--exclude` if the task already belongs to the library. The command returns raw generated answers so that trailing text can be inspected. Use `--variant cass` for the preceding operator or `--variant z_only` for the control with no projection.

The Python entry points are [adapt_contextual and build_contextual_operator](../../src/cass/contextual.py). The first accepts a model, dictionary, stored contextual means and four pairs. The second takes precomputed states and a sparse code. `ContextualOperator.generate` applies prefill-only hooks to batches of raw queries and removes the hooks after each batch.

## Reproduce the comparisons

[Selection scores](selection.json) use development seeds 10–12. The chosen rule is the same for all three models. [Test scores](heldout.json) use seeds 41–43 on the other 45 tasks. Each task carries the same weight after averaging seeds. Confidence intervals resample tasks, with one shared task draw across the three models for the fixed-model average. The average describes these three specific models. It does not estimate the performance of arbitrary model families.

```bash
study=optimization/2026-12-operator
python "$study/evaluate_variants.py" dev
python "$study/evaluate_variants.py" test
python "$study/check_operator.py"
python "$study/check_integration.py"
```

The first two commands use numeric CSVs plus NumPy and pandas. The last two exercise the compiled operators and hooks on CPU with PyTorch and Transformers. To generate predictions, mine Llama's library and run the two [transfer calibrations](../2026-12-cycle2/README.md) first. Run the development and test stages in order.

```bash
for stage in dev test
do
  for model in llama31-8b qwen25-base mistral-it
  do
    python "$study/operator_study.py" "$model" "$stage"
  done
  python "$study/evaluate_variants.py" "$stage" --export
done
```

The development runner uses the reference implementations of the candidates. The test runner compares the public implementation against the reference on the bare states before generating with the public implementation. Export verifies the example draws and query sets, re-scores each prediction and checks that all task and seed cells are present. Use separate working directories when changing checkpoints or protocols.

## Per-task calibration and matched controls

The [second protocol](adaptive-protocol.md) uses fresh demonstration seeds 51–53. The [calibrator](../../src/cass/self_calibration.py) scores answers strictly outside the three examples used for each fold. It chooses a gain, reference and shared-coordinate setting once per task, then rebuilds the winning operator using all four examples.

| CLI name | Intervention |
|---|---|
| `cass` | Original contextual reference at gain 1.5 |
| `recenter` | Change the reference to the target direction |
| `restore` | Recenter and restore the shared coordinate |
| `shared` | Restore the shared coordinate after the original correction |
| `z_only` | Keep the scaled demonstration step and disable the skill projection |
| `z_shared` | Restore the shared coordinate after z-only |
| `auto` | Use the four-fold choice among 12 projected operators |

The independently calibrated z-only comparator selects among six choices with no projection. Its validation calls are charged only to that comparator. Both fixed and calibrated paths use the same bare serving prompt. On the 45 Llama targets a fixed update uses about 1,014 setup tokens. Per-task calibration adds 725 for the strict contexts and 459 for prompt and answer prefixes, totaling about 2,198. See [token counts](calibration_costs.json).

```bash
study=optimization/2026-12-operator
python "$study/evaluate_calibration.py"
python "$study/check_calibration.py"
```

The first command verifies the recorded choices from their scores and regenerates [calibration.json](calibration.json) on CPU without loading a model. The second checks causal scoring with randomly initialized weights on CPU. Rebuild the scores from model outputs as follows.

```bash
for model in llama31-8b qwen25-base mistral-it
do
  python "$study/calibrate_tasks.py" "$model"
  python "$study/shared_control.py" "$model"
done
python "$study/evaluate_calibration.py" --export
python "$study/calibration_costs.py"
```

The export checks that both runs used the same examples, test queries, inferred skills, scale and layers. It verifies repeated predictions where the selected settings equal the fixed controls. The cost calculation uses the first 20 test inputs per task and the local Llama tokenizer. It excludes generated tokens and offline dictionary mining.
