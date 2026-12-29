# Reproducing ordered CASS

[Project overview](../../README.md) · [Table index](#table-index) · [Full experiment run](#full-experiment-run) · [Controls](#what-the-controls-measure)

Run the commands below from the **repository root**. File names in the tables are relative to this study directory unless a path is given. The current paper uses frozen attention operators and ordered execution. The [historical index](../README.md) describes earlier residual steering experiments with different methods and table numbers.

## Rebuild from scores

```bash
python -m pip install -r requirements.txt
python scripts/28_paper.py --tables-only
python scripts/28_paper.py
```

The first run produces `paper/results.md`, LaTeX rows under `paper/tables/` and a [statistics file](paper_stats.json). The second also draws the result plots, using the recorded projections, weights and timing measurements. Inter is the original plot font. Systems without it use DejaVu Sans. LaTeX files are table bodies for the manuscript template. The Markdown summary is standalone.

### Table index

Each output name below is a `.tex` file in `paper/tables/`. The score files and [table generator](paper_tables.py) are included.

| Table | Question | Main inputs | Output names |
|---|---|---|---|
| 1 | Which shared direction should we remove? | [Geometry](paper_geometry.json) | `geometry` |
| 2 | What does the library add? | [Main](paper_scores_llama.csv), [target-only](paper_scores_direct.csv), [state edits](paper_scores_vectors.csv), [paths](paper_scores_paths.csv) | `main`, `paired`, `routes` |
| 3 | When should CASS search? | [Seeds 20–22](chain_test.csv), [61–63](chain_fresh.csv) | `ablation` |
| 4 | What fits in the same search budget? | [Paths](paper_scores_paths.csv), [restricted](paper_scores_restrict.csv), [full and uniform](paper_scores_full.csv) | `direct` |
| 5 | How much do search and execution order contribute? | [Main](paper_scores_llama.csv), [new pairs](chain_extra.csv), [ordered and reversed](chain_order.csv) | `pairs` |
| 6 | Do the results transfer across models? | [Llama 8B](paper_scores_llama.csv), [Llama 3B](paper_scores_small.csv), [Qwen 4B](paper_scores_qwen.csv) | `models` |
| 7 | What does reuse cost? | [Timings and tokens](paper_cost.json), [decisions](paper_scores_llama.csv) | `cost`, `tokens` |
| 8 | Which token roles receive steering? | [Gain schedules](adaptive.py) | `schedules` |
| 9 | Which tasks improve or regress? | [Task scores](paper_scores_llama.csv) | `loto`, `novel`, `compound` |
| 10 | Which step fails? | [Fixed pairs](chain_order.csv), [main](paper_scores_llama.csv), [new pairs](chain_extra.csv) | `order_compound`, `order_extra` |
| 11 | How do depth and library size affect recall? | [Retrieval](paper_layers.json) | `layers` |
| 12 | How much do demonstrations change the result? | Same three model files as Table 6 | `seed_llama`, `seed_small`, `seed_qwen` |
| 13 | How does CASS handle applications? | [Mapping, classification and extraction](paper_scores_apps.csv) | `apps` |

The generator also exports `baselines.tex` for a [historical study](../2026-12-baselines/README.md) using [archived scores](../2026-12-baselines/scores.csv). Its demonstration seeds are separate from the main benchmark. Table 2 reruns its controls on the main draws.

### Reading the scores

Each backbone has 135 rows, one for each of 45 tasks and three demonstration draws. Each draw has 2,216 evaluation inputs, for 6,648 predictions per method and model. Compute accuracy within a task and draw, average over that task's draws, then average over tasks. Percentages in the paper are 100 times the CSV fractions. Differences use unrounded scores. [Paired intervals](chain_report.py) resample tasks 50,000 times with seed 124, keeping each task's draws together.

| Column | Meaning |
|---|---|
| `to`, `adaptive`, `chain`, `icl4` | Four-example Task Operator, Direct, CASS and four-shot prompting |
| `line_*` | Exact first nonempty line, with normalized whitespace and punctuation retained |
| `search` | The confidence check requested a search |
| `two` | The chosen program needs a second call on each query |
| `path` | `adaptive` for Direct, a skill name for one call, or two names separated by a vertical bar |
| `guard_skill` | CASS with the confidence check in the analysis and additional-pair files |

On Llama-3.1-8B the expected counts are 66 searches and 13 two-call decisions. The main CASS means are 71.41% on All 45 and 75.45% on Compound10. Application probes use accuracy for mappings and classification and token F1 for entity extraction. Keep these metrics separate.

### Figures

| Figure | Inputs | PDF in `paper/figures/` |
|---|---|---|
| 1 | [Method diagram](../../assets/cass-overview/tikz/README.md) and [recorded example](../../assets/cass-overview/compound-case.json) | `cass-overview.pdf` (optional) |
| 2 | [Projected contrasts](paper_map.npz) and [cosines](paper_geometry.json) | `skills.pdf` |
| 3 | Task means in Table 2 | `results.pdf` |
| 4 | Model scores in Table 6 | `models.pdf` |
| 5 | [Seed 81 state projections](trace_states.npz) | `states.pdf` |
| 6 | [Group weights](paper_recipes.csv) and [retrieval counts](paper_layers.json) | `compound.pdf` |

For Figure 1 install XeLaTeX with TikZ and run the optional export. This also creates an editable PowerPoint slide. The PNG preview is already included.

```bash
python -m pip install python-pptx pymupdf fonttools
python scripts/28_paper.py --overview
```

## Full experiment run

Follow the [GPU setup](../../README.md#run-the-experiments) first. Use Linux, Python 3.10–3.12, PyTorch with BF16 CUDA support, Transformers 4.57.1 and the exact Task Operator revision in [requirements-gpu.txt](../../requirements-gpu.txt). The three checkpoints are loaded sequentially. Model downloads and credentials are managed outside this repository.

```bash
python scripts/reproduce.py --dry-run
python scripts/reproduce.py --check
python scripts/reproduce.py
```

The [runner](../../scripts/reproduce.py) lists the exact commands with `--dry-run`. The preflight loads the task splits, checks local model files and tokenizers, and checks CUDA support. For an individual stage use `python scripts/reproduce.py --stage NAME` after its inputs are ready.

| Stage | Work performed | Completion check |
|---|---|---|
| `bank` | Filter source inputs, mine Llama-3.1-8B contrasts and attention operators | 32 entries in `clean_bank/` with 48 contexts each |
| `analysis` | Estimate permutations, compute held-out losses, test search restrictions, run additional pairs and reverse order | 24 development rows, 135 rows per analysis group, 36 new-pair rows and 22 order tests |
| `main` | Run seeds 81–83 and the matched target, representation, retrieval and exhaustive controls | 45 rows each in `chain_confirm.jsonl`, `paper_82.jsonl` and `paper_83.jsonl`, 135 per control |
| `transfer` | Mine independent Llama-3.2 and Qwen3 libraries and run the separately filtered application study | 135 rows per additional model, 36 application rows |
| `diagnostics` | Recompute geometry, retrieval, hidden states, timing and token counts | `paper_geometry.json`, `paper_layers.json`, `trace_map.npz`, `trace_states.npz` and `paper_cost.json` |
| `report` | Re-score predictions, verify matching examples and query sets, compute intervals and regenerate all result tables and plots | `paper/results.md`, `paper/tables/`, `paper/figures/` and `paper_receipt.json` |

Use a fresh checkout for a new configuration. Repeated runs can reuse completed records and cached tensors by task and seed. Changing weights or inputs under the same keys can mix runs. Use a separate checkout for comparisons. Keep other workloads off the GPU during `diagnostics`. Different kernels or batch shapes can change BF16 predictions, timing and close path decisions. The verification steps check paired records and may stop on differences.

The study starts from the released tasks and fixed development choices. It uses the original 15 synthetic mappings as data. It does not call an external language-model API. The six analysis draws use seeds 20–22 and 61–63. Additional pairs use 71–73. The application probes use 20–22 with their own filtered bank. A clean run estimates Task Operator from each draw and generates the four-shot control directly. For older local runs, the verifier can read the original matched prompting ledger.

### Run checks separately

The CPU integration tests use a tiny randomly initialized transformer, the local Llama-3.1 tokenizer, Function Vectors data and the GPU environment's Python dependencies. They test filtering, calibration, path selection, operator extraction, confidence decisions and uniform shortlist probabilities.

```bash
python -m unittest discover -s optimization/2026-12-skill-to -p 'test_*.py' -v
```

After inference, `python scripts/28_paper.py --verify-raw` is the report stage on its own. It needs the locally generated JSONL predictions. For a checkout with only the public data use `python scripts/28_paper.py --tables-only`. The [receipt](paper_receipt.json) lists checksums of the original prediction and measurement files.

## What the controls measure

The additional controls read the three completed Llama-3.1-8B ledgers. Zero-shot uses the bare question, and ICL-1 uses the first example of each draw. Task vector, function vector and conceptor keep the settings in ../2026-12-baselines/single_layer_dev.json. ICV uses the fixed development strength of 0.05. Both residual controls use the filtered library with layers 12 and 16 and gain 1.5. The contrast-only control retains the dictionary-dependent norm scaling.

The path controls recompute the sparse shortlist from the same examples whenever the gate triggers. They check that replay selects the recorded path before changing the search. Single skill removes ordered pairs. Both restricted only admits a first step from the sparse shortlist. Cosine fills the same number of slots by anchor cosine. Disjoint random samples the same number outside the sparse list, using seed 14321 plus the demonstration seed. Different lists need not produce identical numbers of valid paths because a blank intermediate disqualifies a pair. Identical paths reuse their recorded predictions. The verifier checks every key, example, query, prediction count, gate and selected skill, then computes both metrics and pairs draws by task.

The extra cosine restrictions were added after comparing full search on these draws. Direct remains eligible under all restrictions. If the chosen cosine path has two steps, we rescore the shortlist with the original batch shapes and verify that the full search returns the original winner. We then filter the scored candidates. An unrestricted winner already admissible in the reduced set is also optimal over that set. The scope counts in Table 4 describe candidate paths, with the same number per task for the two retrieval rules. The scores include all 45 tasks. The intervals in paper_stats.json resample paired task means and describe these same draws.

The exhaustive control holds the confidence decisions fixed. It searches the entire eligible library on each of the same 66 uncertain draws. `full_single` scores only the 31 or 32 single operators. `full` also admits every ordered pair with distinct operators. These follow-up comparisons use the original thresholds. Reusing these scores, `uniform` averages over every endpoint subset of the same size as the sparse list. For each endpoint, take its best qualifying path. Rank endpoints by loss, preserving library order on ties. The endpoint at rank j wins in choose(N-j, m-1) of the choose(N, m) distinct subsets of m out of N. Subsets with no qualifying endpoint use Direct. We compute expected accuracy, full-line match and pair count by weighting each path's actual predictions. The uniform budget refers to one such draw. Computing this expectation offline required scoring the full library.

Run timing on an idle device. Each model mines its own library from 48 contexts per source. Input filtering uses the union of case-folded target query and few-shot pool strings. LOTO removes the target from all library operations. The application driver filters its additional inputs and checks the matching archived TO records if available. It can regenerate TO when no application archive is present. BF16 predictions may depend on batch shape. We compare against the appropriate TO run for each study.
