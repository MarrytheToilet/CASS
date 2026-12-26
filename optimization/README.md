# Reproducing the CASS experiments

Start with the [main README](../README.md) for model and data setup.
All paths and commands below assume the repository root is the working directory.

The current paper uses [ordered CASS](2026-12-skill-to/paper.md). Start with
`python scripts/28_paper.py` to regenerate the paired comparisons, manuscript table
bodies and result figures. See the [score ledger](2026-12-skill-to/paper_stats.json)
and the [baseline setup](2026-12-baselines/README.md).

## Historical two-layer experiments

The following sections document the previous residual intervention and its figure numbers.
They do not describe the ordered execution results.

| Result | Experiment | Published data |
|:--|:--|:--|
| Main accuracy, matched correction and self-check | [Round 4](2026-11-round4/round4_gpu.py) | [Scores for 57 tasks × 3 seeds](2026-11-round4/scores.csv) |
| Four-example steering and retrieval baselines | [Protocols and rerun instructions](2026-12-baselines/README.md) | [45 tasks × 3 seeds](2026-12-baselines/scores.csv) and [paired inference times](2026-12-baselines/timings.csv) |
| Compound support intervention | [Round 5](2026-11-round5/round5_gpu.py) | [Support scores](2026-11-round5/support_scores.csv) and [matching details](2026-11-round5/compsupp_matching.json) |
| Other models and correction strengths | [Round 5 analysis](2026-11-round5/round5_analyze.py) | [Four models × four suites](2026-11-round5/xmodel_final.json) |
| Single-layer controls, geometry and mining cost | [Round 3](2026-11-round3/round3_offline.py) | [Analysis](2026-11-round3/round3_results.json) and [timings](2026-11-round3/cost.json) |
| New draws, strict routing, 12 additional tasks and two more models | [Follow-up protocols](2026-12-cycle2/README.md) | [All estimates](2026-12-cycle2/results.json) |
| Per-task calibration, fixed updates and control comparisons | [Operator experiments](2026-12-operator/README.md) | [Paired results](2026-12-operator/calibration.json) and [setup costs](2026-12-operator/calibration_costs.json) |
| Prompt-token accounting | [Token counter](2026-11-v2/token_costs.py) | [Token counts](2026-11-v2/token_costs.json) |
| First-round operator, library size and multi-word tasks | [November v2](2026-11-v2/RESULTS_tables.md) and [Round 2](2026-11-round2/RESULTS_tables.md) | [Library size](2026-11-round2/libsize_curve.csv) and [multi-word scores](2026-11-round2/multitoken.csv) |

### Check the earlier results on CPU

```bash
python scripts/26_report.py
python optimization/2026-12-baselines/report.py --timing
python optimization/2026-12-operator/evaluate_calibration.py
python optimization/2026-11-round5/round5_analyze.py support_snapshot
python optimization/2026-12-cycle2/analyze.py
```

These commands read numeric summaries with NumPy and pandas. No model is loaded.

The [report](../scripts/26_report.py) averages seeds 20, 21 and 22 within each task.
For each comparison it sorts tasks by name, takes paired differences and resamples
whole tasks 50,000 times with NumPy seed 20260927. The 2.5th and 97.5th percentiles
give the interval. The two-sided p-value is twice the smaller bootstrap tail probability at zero.
Rounding takes place after aggregation.

| Column in `scores.csv` | Meaning and source |
|:--|:--|
| `task`, `suite`, `seed`, `dev` | Task, evaluation suite, demonstration seed and development flag. LOTO20 keeps LOTO tasks with `dev=0`. |
| `cass`, `z_only` | Round 4 `llama_confirm.jsonl`, configurations `full_L12-16_g1.5` and `zonly_L12-16_g1.5`. |
| `check_cass`, `check_icl3`, `route_icl4` | Round 4 `llama_route.jsonl`. The first two scores use the demonstrations. The third is ICL-4 on the test queries. |
| `zero`, `icl1`, `icl4`, `dict_free`, `first`, `first_z` | September `extension_confirm.jsonl`. The last two columns compare the earlier two-factor gate with its own control. |
| `original` | September `signature_confirm.jsonl`, original steering with routing disabled. |
| `oracle`, `icl10` and library or demonstration baselines | November v2 `llama_e1.jsonl`. The oracle uses the target's own mined entry. |

The self-check uses `route_icl4` when `check_icl3 > check_cass`, otherwise it uses
`cass`. The steering check reuses three signature components. The omitted pair appears
in their contexts. The [strict check](2026-12-cycle2/strict_check.py) rebuilds every
fold without that pair. Test queries
are disjoint from all demonstrations.

The development grid covered 72 settings on 12 tasks. Eight configurations also
ran on all 57 targets. The alignment gate and the earlier product gate are both
reported. The [new demonstration draws](2026-12-cycle2/llama31-8b.csv) reuse the
same 45 non-development targets and test queries with seeds 31, 32 and 33.

The main table's standalone ICL-4 column uses the archived `icl4` reference.
Routing reran ICL-4 on the same test inputs. The report shows both runs so their
small differences remain visible. The demonstration-count sweep also reran ICL-1.

For the [compound intervention](2026-11-round5/support_scores.csv), `both` records
whether the inferred set includes both known components. The matched comparison keeps
wrong supports with `rank_coherence_matched=True`. Average matched draws within a
task and seed, then seeds within a task. Compare against the inferred score on those
same 19 task–seed pairs across eight tasks. The matched swap changes only the projection of
the difference between the reference and the current state. It preserves the gate
and the projected demonstration step. The full ten-task comparison rebuilds
the operator and uses all 30 pairs.

## Generate new predictions

Follow the [setup instructions](../README.md#run-the-experiments) before running these commands.
The first command mines activation contrasts and signatures. The GPU runners append
one JSONL record per task, seed and configuration. Use a separate checkout when
changing the model weights, data or scoring protocol to avoid mixing runs.

```bash
python optimization/2026-11-v2/mine_llama.py
python optimization/2026-11-round4/round4_gpu.py confirm
python optimization/2026-11-round4/round4_gpu.py route
python scripts/26_report.py --from-ledgers
```

The defaults evaluate the alignment gate and matched z-only control at layers 12 and
16 with gain 1.5. The router tests the full configuration. A fresh run can reproduce
these rows without the historical prediction archive. The optional `--check-archive`
flag on the mining script compares new tensors against the September tensor caches.

### Ablations and support controls

```bash
python optimization/2026-11-round5/round5_gpu.py ablate
python optimization/2026-11-round5/round5_gpu.py repr
python optimization/2026-11-round5/round5_gpu.py sens
python optimization/2026-11-round5/round5_gpu.py compsupp
python optimization/2026-11-round5/round5_analyze.py llama compsupp
```

The four groups vary the solver and injection, the skill representation, the example
count and layers, and the selected skills. The last group uses the fixed
[neighbour and random supports](2026-11-round3/compsupp_meta.json).
The optional `grid` command in Round 4 evaluates settings on the 12 development tasks.

### Cross-model runs

Place `Qwen3-4B`, `Qwen3-8B` and `Llama-3.2-3B-Instruct` under `CASS_MODELS_DIR`.
The first three commands reuse the checked-in layer selections and generate the
model-specific caches and reference predictions.

```bash
python optimization/2026-11-v2/e3_models.py qwen3-4b
python optimization/2026-11-round2/e3_round2.py qwen3-8b
python optimization/2026-11-round2/e3_round2.py llama32-3b-it
for model in qwen3-4b qwen3-8b llama32-3b-it
do
  for scale in 0.25 0.5 1
  do
    python optimization/2026-11-round5/round5_gpu.py xmodel --model "$model" --corr "$scale"
  done
done
```

The [final summary](2026-11-round5/xmodel_final.json) reports development-set selection
and held-out results for each model. Rebuilding it with `round5_analyze.py xmodel_final`
requires the complete cross-model runs and the Llama oracle ledger from November v2.
The command updates the versioned summary.

### Figures

The [figure script](2026-12-figs/draw.py) redraws the skill, hidden-state, results,
compound and transfer plots from a checkout. It needs Matplotlib, NumPy, SciPy and
the Inter font. The export to PNG uses Poppler's `pdftocairo`.

```bash
python optimization/2026-12-figs/draw.py
python scripts/25_readme_figures.py skills states results compound models
```

Plot data that are not in the score tables come from `fig_data.npz` and `fig_data.json`
in the same directory. To rebuild them, run `trace_states.py` on a GPU and then
`build_cache.py`. Both need the local activation caches and ledgers. In the compound
plot, panel (a) uses the 30 fixed CASS runs of Table 2, and panel (b) uses the
first-round gate with 32 to 256 skills.

The [overview source](../assets/cass-overview/) includes 496 pairwise measurements
and the illustrated compound fit. Its renderer also needs XeLaTeX, TikZ and
Unicode Math. The original fonts are Inter, Comic Sans MS and Cambria Math.

```bash
python scripts/23_figs.py overview
python scripts/25_readme_figures.py cass-overview
```

The ablation plot (`python scripts/23_figs.py ablation`) reads the local Round 4
confirmation and Round 5 ablation ledgers.

## Archive and version control

Git tracks scripts, protocols, numeric summaries and figures. The [ignore rules](../.gitignore)
keep model weights, tensor caches, local datasets, raw generation ledgers, logs,
credentials and the manuscript out of the public checkout. The included synthetic
tasks and compound definitions suffice alongside the external Function Vectors data.

With the September, November v2 and Round 4 ledgers restored, rebuild the table
scores to a new file and compare them with the checked-in CSV.

```bash
python scripts/26_report.py --from-ledgers --with-references --export /tmp/cass-scores.csv
diff -u optimization/2026-11-round4/scores.csv /tmp/cass-scores.csv
```

The export refuses to overwrite an existing file. To refresh the tracked support scores
from a complete Round 5 intervention ledger, run `round5_analyze.py export_support`
in the Round 5 directory. Historical server launchers depend on the original
compute environment. For the current study, use the [experiment guide](2026-12-skill-to/paper.md).
