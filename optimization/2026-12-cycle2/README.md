# Follow-up experiments for the revised manuscript

The [protocol](protocol.md) records the original comparisons and a later calibration check. All scores concern the contextual operator. Each control keeps dictionary-based norm scaling. Setting the correction weight to zero isolates the benefit of the projected update.

## Reproduce the estimates on CPU

Run from the repository root with NumPy and pandas. The CSVs contain one row per task and demonstration seed. The selection files record the layer grids and the individual development scores.

```bash
python scripts/26_report.py
python optimization/2026-12-cycle2/analyze.py
```

The second command rewrites [results.json](results.json). To inspect just one comparison, append `--jobs strict` or `--jobs llama31-8b`. Differences and their 95% percentile bootstrap bounds are in percentage points. Means are proportions. The resampling unit is the task after averaging its three draws. The script uses 50,000 repetitions and NumPy seed 20260927 with tasks in alphabetical order. Pooled45 counts 20 non-development library targets, 15 novel tasks and 10 compounds once each. The 12 development tasks are included only in LOTO32. The intervals describe variation across these tasks. They do not adjust for the earlier comparison of gates.

| Score files | Interpretation |
|---|---|
| [Development grid](development_grid.csv), [eight configurations](gate_comparison.csv) | The first file averages 36 observations per configuration. The second retains scores for all 57 tasks and three draws per configuration. The 288 overlapping observations match exactly in the archived runs. |
| [New draws](llama31-8b.csv) | Same 45 tasks and queries as the pooled comparison. Only the demonstration seeds change to 31, 32 and 33. Product denotes the two-factor gate evaluated in the same run. The archived first-round comparison is separate. |
| [Strict check](strict.csv) | Each fold excludes one pair throughout extraction. The three remaining inputs each have two possible context orders. We score the four steered and four ICL-3 answers. Ties steer. Both routers share the saved CASS and ICL-4 test scores from [Round 4](../2026-11-round4/scores.csv). Random routing at share p has expected accuracy (1−p) times mean steering accuracy plus p times mean ICL-4 accuracy. |
| [Applications](applications.csv) | Six additional mappings, three classification tasks and three entity types. Only the two letter tasks require case-sensitive mapping answers. Entity scores use token F1. The other tasks use the first-words or label scorer as specified in [applications.py](applications.py). Do not average the three types together. |
| [Qwen2.5](qwen25-base.csv), [Mistral](mistral-it.csv) | Frozen relative layer positions and full correction. The ICL-4 arm uses exactly the same examples. |
| [Calibrated Qwen2.5](qwen25-base-cal.csv), [calibrated Mistral](mistral-it-cal.csv) | A secondary comparison after model-specific layer and scale selection. See the development scores for [Qwen2.5](qwen25-base-selection.json) and [Mistral](mistral-it-selection.json). The 45-task comparisons exclude the calibration tasks. |
| [Qwen2.5 repeat](qwen25-base-repeat.csv), [Mistral repeat](mistral-it-repeat.csv) | Repeat each calibration result on seeds 31, 32 and 33. The selected layer pair and multiplier are unchanged. |

## Rebuild from model outputs

Follow the [data setup](../../README.md#run-the-experiments) and use a fresh working directory for a new run. The three checkpoint folders under `CASS_MODELS_DIR` are `Llama-3.1-8B-Instruct`, `Qwen2.5-7B` (base) and `Mistral-7B-Instruct-v0.3`. The additional runs used a single A800, BF16, SDPA, Transformers 4.57.1 and PyTorch 2.12.1. All models use the same plain Q/A format, eight-token greedy decoding and last-prompt-token interventions. Each model mines its own library. Library targets are excluded before computing the shared direction.

```bash
python -m pip install "sentencepiece==0.2.1" "protobuf==5.29.5"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
checks=optimization/2026-12-cycle2
python optimization/2026-11-v2/mine_llama.py
python "$checks/strict_check.py"
python "$checks/applications.py"
python "$checks/transfer.py" llama31-8b
for model in qwen25-base mistral-it
do
    python "$checks/transfer.py" "$model"
    python "$checks/calibrate.py" "$model"
    python "$checks/replicate.py" "$model"
done
python "$checks/analyze.py" --export strict applications llama31-8b qwen25-base mistral-it qwen25-base-cal mistral-it-cal qwen25-base-repeat mistral-it-repeat
python optimization/2026-11-v2/token_costs.py
```

Each runner resumes its own JSONL ledger. The export validates the task splits and draws, re-scores predictions, checks the selection grid and replaces the corresponding numeric snapshots. It uses the existing Round 4 serving scores for both routing policies. The token counter needs the Llama tokenizer and both routing snapshots. It charges 24 positive prompts and four bare inputs, then the optional eight check inputs. Strict checking also charges 24 new positive prompts and reuses the bare inputs. Output tokens and one-time library mining are separate.

To audit the historical gate comparison from the original ledgers, use the following commands. The short Round 4 defaults alone cover only two of the eight configurations.

```bash
r4=optimization/2026-11-round4
configs=$(head -n 1 optimization/2026-12-cycle2/gate_comparison.csv | cut -d, -f5-)
python "$r4/round4_gpu.py" grid
python "$r4/round4_gpu.py" confirm --configs "$configs"
python optimization/2026-12-cycle2/analyze.py --export gates
```

The gate audit checks exact agreement with the released primary scores. A new machine can produce small numerical differences in generation. Preserve historical files and investigate any mismatch before combining runs. We have no archived rule establishing that the final gate was selected solely on the development tasks.
