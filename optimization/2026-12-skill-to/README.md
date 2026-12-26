# Ordered CASS

The [current paper experiments](paper.md) use 48 source contexts, direct calibration, a confidence check and ordered execution. The remaining notes track development and exploratory results.

## Improving a four-example Task Operator

The [ordered execution study](chain.md) tests whether a retrieved skill can act on the output of a previous one. It includes a [four-example runner](chain_steer.py), a [sample job](chain_example.json) and matched retrieval controls.

The [adaptive method](adaptive.md) selects intervention positions and strengths from the four given examples. Start there for the runnable entry point, schedule selection, single-call comparisons and optional prefix reuse. The experiments below establish the fixed-reference baseline.

This folder contains exploratory experiments on Llama-3.1-8B-Instruct. The earlier two-layer CASS and the all-layer attention operator are different interventions. The two-layer experiment is in [early.py](early.py). The other experiments use the four-example [Task Operator adaptation](../2026-12-baselines/README.md).

## Fixed-reference results

At each block, template slot and attention head, write the target operator as a pair of coefficients T = (w, b) acting on the head output as w x + b. Let M be the average three-demonstration operator from the available library. Apply T + 0.2 (T − M) once during adaptation and clip only the new multiplier w to [0, 1]. The same replay hooks work with the resulting coefficients. This amplifies deviations from typical library behavior while preserving the shared reference. The scalar 0.2 came from the skill-weighted development loss comparison. The uniform mean was initially a control. These comparisons are exploratory.

| Demonstration seeds | Four-example TO | Skill-weighted reference | Uniform reference | Uniform minus TO in points, 95% interval |
|---|---:|---:|---:|---:|
| 20–22 | 0.6488 | 0.6590 | 0.6650 | +1.62 [0.12, 3.46] |
| 61–63 | 0.6490 | 0.6566 | 0.6672 | +1.82 [0.47, 3.51] |
| All six draws | 0.6489 | 0.6578 | 0.6661 | +1.72 [0.36, 3.44] |

The uniform reference improved the mean in each draw. Of the 45 task means, 22 improved, nine tied and 14 decreased. Omitting the largest improvement leaves +1.11 points. All six draws use the same 45 tasks and test queries. The result concerns the four-example TO adaptation. The original two-layer CASS uses a different dictionary and has a separate paired control.

## Use the correction

[correction.py](correction.py) requires only PyTorch. To adapt an existing TO circuit, use the same model, Q/A format, five template ranks and one broadcast record each for content and output. Obtain the circuit from the aggregation step of [transfer_to.py](../2026-12-baselines/transfer_to.py). The reference is fixed per library. It can be cached for all out-of-library tasks.

```python
from correction import load_mean, adjust_circuit

# Working directory is this folder. Exclude the target before pooling.
reference = load_mean("bank/llama31-8b", target=task_name)
adjusted = adjust_circuit(circuit, reference, strength=0.2)
```

The optional local reference.pt contains the mean over all 32 library tasks. Regenerate it from bank.py when needed. For targets in the library, always use load_mean with the actual task name to construct the 31-task reference. For a new task outside the library, the following reuses the full mean.

```python
import torch
from correction import adjust_circuit

saved = torch.load("reference.pt", map_location="cpu", weights_only=True)
assert saved["model"] == "llama31-8b" and task_name not in saved["tasks"]
adjusted = adjust_circuit(circuit, saved["reference"])
```

## Reproduce numerical summaries on CPU

From the repository root, the first three commands require NumPy and pandas. They read the saved per-task scores. The unit tests require PyTorch.

```bash
s=optimization/2026-12-skill-to
python "$s/report.py"
python "$s/followup_report.py"
python "$s/application_check.py"
python "$s/test_correction.py"
```

Use 12 development tasks (seeds 10 and 11, 12 queries per draw). The remaining 45 tasks comprise 20 held-out library targets, 15 novel tasks and 10 compounds. Each evaluation draw has 2,216 queries. The input prompts and examples agree across arms in each cell. The primary metric compares the first target-length sequence of words, preserving case on compounds. The follow-ups also check the entire first answer line. Generation is greedy with a limit of eight tokens and no fallback to prompting. The scripts average draws within task, then weight the 45 tasks equally. The paired bootstrap resamples these 45 task means 50,000 times in alphabetical task order with NumPy seed 20260927. Intervals are nominal percentile intervals without adjustments for exploratory comparisons.

## What each comparison tests

- [bank.py](bank.py) mines 12 paired three-shot and ten-shot measurements for each of 32 known tasks. The final three demonstrations and the query are identical in each pair. [replay.py](replay.py) reserves 16 additional examples per entry to measure answer token loss after changing the active prompt positions or omitting one group of four layers. Generation batches multiple methods with the same affine formula as the upstream hooks. Batch shape changes BF16 rounding. Compare each variant with the TO row in its own run. On seeds 20–22 the primary TO mean is 0.11 points below the archived Table 11 mean.
- [cache.py](cache.py) creates one target operator from four leave-one-out contexts and the model's own answers. It also computes the CASS support, normalized group coefficient norms and nearest anchor. Each library target is excluded before estimating the shared direction, constructing the dictionary, pooling factors and selecting positions. New draws change demonstrations, with the test queries held fixed.
- [compare.py](compare.py) and [methods.py](methods.py) record the development grid in [plan.json](plan.json). The correction chosen by accuracy, with answer loss as a tiebreaker, adjusts attention odds using the three-to-ten-shot change at strength 0.3. The skill, mean and nearest columns refer to that adjustment. The secondary loss-based rule selects contrast at 0.2. Its columns are nll and nll_mean. The free control changes context odds by one global scalar. The position controls select a mask using the historical loss profiles. The sparse24 and mean24 arms leave eight of 32 blocks unchanged, while the replay implementation still processes all blocks. No timing claim follows from the count of active blocks.
- [matched.py](matched.py) repeats the correction at 0.2 against three possible references, the identity, uniform mean and CASS-selected mean. The identity reference scales the residual of TO without using historical data. [contrast.py](contrast.py) also searches a wider grid on development loss after the initial comparison. Its independent strengths are 0.3, 0.6 and 0.4 respectively. The matched columns in that run fix the strength to 0.4.
- [probes.py](probes.py) uses four additional unlabeled library inputs with all four target pairs shown as demonstrations. This changes the extraction budget. It screens exact normalized duplicates against evaluation and demonstration pools before sampling. A development search selects the new template factors while keeping the original content and output factors. The pilot compares skill-guided, nearest-task and random inputs on seed 20 only.
- [early.py](early.py) retains the original CASS final-colon update at blocks 12 and 16. It mines separate dictionaries at the A and the token ending in a newline immediately preceding it. Profiles use the loss of the first answer token on 16 reserved examples per library entry, with a mean activation shift as a proxy. The development grid chooses a fixed position and gain. The skill and nearest controls can select either position or keep only the colon. The skill_z arm disables the added position's correction while preserving the original final-colon operator. No TO factors are involved.
- [application_check.py](application_check.py) reuses the 12 tasks and scoring rules in [the application study](../2026-12-cycle2/applications.py). It uses the frozen strength grid choices plus the original uniform correction at 0.2. Mapping accuracy, classification accuracy and entity token F1 are reported separately.

## Rebuild from the model

Follow [the baseline setup](../2026-12-baselines/README.md) including the pinned upstream package. The commands require the November Llama caches and the four-example TO ledger. Work in a **fresh copy**. Keep the distributed snapshots for comparison. Move the generated plan and profile JSON files and score CSVs aside in that copy before rebuilding. The scripts check existing plan files against the exact development rows and stop if they differ. All local ledgers and tensor caches are excluded from Git.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
s=optimization/2026-12-skill-to
python optimization/2026-11-v2/mine_llama.py
python optimization/2026-12-baselines/transfer_to.py
python "$s/bank.py"
python "$s/replay.py"
python "$s/cache.py" --splits dev test fresh
for split in dev test fresh
do
    python "$s/compare.py" "$split"
done
python "$s/contrast.py" dev
python "$s/contrast.py" fresh
python "$s/matched.py" fresh test
python "$s/probes.py" dev
python "$s/probes.py" test --first-draw
python "$s/early.py" mine dev test
python "$s/application_check.py" --run
python "$s/report.py" --verify "$s"
python "$s/followup_report.py" --verify "$s"
python "$s/application_check.py" --verify "$s"
```

With local ledgers, verification reconstructs task and seed keys, rechecks examples and query lists, rescores generations and compares the saved configuration hashes. The probe audit also reconstructs the sampled inputs. The numerical snapshots can be checked without access to private ledgers or model weights.

## Inspect prediction changes

```bash
python optimization/2026-12-skill-to/diagnostics.py
```

[changes.csv](changes.csv) counts answers that switch from incorrect to correct or the reverse when comparing nll_mean with the same-batch TO. Of 13,296 generations, 395 switch to correct and 177 switch to incorrect. Three tasks account for 70.5% of the net change in task-average accuracy. In the comparative task 82 of 89 fixes replace a copied input with the input plus “er”. In the currency task 37 of 48 fixes add a parenthesized three-letter currency code. These patterns describe changes in output form. They do not establish improved factual recall. Run diagnostics.py with --verify and the ledger directory to reconstruct the counts.
