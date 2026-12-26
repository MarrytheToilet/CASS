# Four-example steering comparisons

Table 11 tests two questions. Can a nearest skill supply the correction, and how does the two-layer update compare with other ways of encoding examples? All commands below run from the repository root.

## Check the results on CPU

```bash
python -m pip install numpy pandas
python optimization/2026-12-baselines/report.py --timing
```

Each row of [scores.csv](scores.csv) records one task and one demonstration draw. The 45 tasks comprise 20 held-out library tasks, 15 new tasks and 10 compounds. The 12 development tasks are excluded. Each method sees the same four target examples for a given task and seed (20, 21 or 22), then answers 2,216 bare queries per seed in total. All methods use the plain Q/A template, no routing, and greedy generation up to eight tokens. We use the [same first-words match](../../src/cass/evaluate.py) throughout, preserving case on compounds.

The comparison fixes the example budget on the target task. CASS and the retrieval controls also have a library of past tasks. The methods differ in development work, adaptation and where they intervene. To isolate the effect of the correction with a fixed demonstration step, compare `cass` to `z_only`. The other comparisons measure whole procedures.

Each accuracy is a macro-average over tasks, averaging the three seeds within each task first. The 95% intervals are the 2.5th and 97.5th percentiles from 50,000 paired draws of 45 tasks with replacement, sorted by task name before resampling (NumPy generator seed 20260927). Positive differences favor CASS. The intervals are nominal. The two reference columns are checked against the original [Round 4 scores](../2026-11-round4/scores.csv).

## What the rows do

| Column | How the update is estimated | Where it is applied |
|:--|:--|:--|
| `cass`, `z_only` | The same four cached contrasts, dictionary, group LASSO, scaling and gain 1.5. The second sets the correction weight to zero. | Last prompt token, blocks 12 and 16 |
| `cos1`, `cos5` | Select one or five anchors by cosine to the signature. Project onto each basis independently, then recompute weights, scale and gate. This keeps the example direction, unlike the anchor-only row in the main table. | Same as CASS |
| `tv` | [Task vector](https://arxiv.org/abs/2310.15916) from the mean residual state of four three-example prompts, rotating the query. | Replace the last prompt state at block 16 |
| `fv` | [Function vector](https://arxiv.org/abs/2310.15213) from the sum of ten attention heads' mean outputs after their output projections. | Add once at block 13 |
| `conceptor` | [Conceptor](https://arxiv.org/abs/2410.16314) with unit aperture. For the four states stacked as X, apply Xᵀ(XXᵀ + 4I)⁻¹X. | Transform the last prompt state at block 16 |
| `icv_all` | Following [ICV](https://github.com/shengliu66/ICV/tree/b187c6387ae41097f5e38182d5a8df7d06ca9ec4), encode inputs and outputs separately. Use the mean difference plus the first centered principal direction. | Norm-preserving edits to every MLP output at every position |
| `to_loo` | Four-example adaptation of [Task Operator](https://arxiv.org/abs/2610.01054) with the authors' extraction, aggregation and replay hooks. | Attention outputs in all 32 blocks, both prompt and generation |
| `to_last` | Same operator, including exactly the same generated pseudo-labels. Keep only replay records for the final prompt token. | Last prompt token, all 32 blocks |

The task vector, function vector and conceptor use the same four leave-one-out contexts. The development search tests all 32 blocks for each method, minimizing mean per-answer token loss on separate development queries (12 tasks, seeds 10 and 11). For the function vector, rank the 1,024 heads by restoring their clean means individually on label-permuted prompts and measuring the increase in probability of the first correct token (four queries per development task, seed 10). The [development record](single_layer_dev.json) stores zero-based head coordinates, intervention effects, per-layer losses and one-based selected block numbers.

For all-layer ICV, choose the best development accuracy across strengths 0.01, 0.03, 0.05, 0.1, 0.2 and 0.3. The selected strength is 0.05. This differs from the main table's top-PC variant, which operates on the CASS signature at two layers.

The [Task Operator protocol](https://github.com/gzxiong/task_operator/tree/590464fdb62c5de6b93760cd3aa65a4f95070bb6) uses eight demonstrations and 32 additional inputs. Here each of the four inputs serves as query once, with the other three pairs as demonstrations. The model supplies the answer used for extraction. We average the four operators. For replay, group the queries by their template and content token indices so that the original hooks can be batched without shifting any position. Both rows are adaptations to this study. The cosine controls use a fixed similarity rule and do not train an ELICIT retriever.

## Timing protocol

[timings.csv](timings.csv) contains one row per request with times in milliseconds. The script uses the first two test queries per task and the seed-20 adaptation, for 90 paired requests. Run it on an otherwise idle GPU. Each request uses batch size one, cached decoding and exactly eight generated tokens. The order of the three methods is shuffled within each request with a fixed seed. The first request has two extra warm-up rounds. The timer synchronizes CUDA on both sides of the generation call. The model, prompt tensors, operators and hooks are ready before timing. Setup, input tokenization, hook registration and text decoding are excluded. These medians characterize these implementations on the A800. Compare them separately from the batch-25, prefix-caching study in Appendix D.

## Regenerate the predictions

Set up the [Llama checkpoint and task files](../../README.md#run-the-experiments) and run the following commands in a fresh checkout. We used BF16, PyTorch 2.12.1 and Transformers 4.57.1 on one A800 80 GB. Task Operator uses eager attention to extract attention statistics and SDPA to serve. The other methods use SDPA. The retrieval jobs can reuse the November dictionary tensors and four-example signatures. For a new checkout, the first model run below creates these files.

```bash
python -m pip install 'git+https://github.com/gzxiong/task_operator.git@590464fdb62c5de6b93760cd3aa65a4f95070bb6'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
b=optimization/2026-12-baselines
python optimization/2026-11-v2/mine_llama.py
python "$b/retrieval.py"
python "$b/icv_all.py"
python "$b/single_layer.py"
python "$b/transfer_to.py"
python "$b/position.py"
python "$b/position.py" --timing
python "$b/report.py" --verify "$b" --timing
```

The runners resume the local JSONL ledgers. The single-layer runner reuses the recorded development choices when present. To repeat the development search, move the development record aside in the fresh checkout before running it. The verifier checks all query lists, examples where recorded, prediction counts, scores, development choices and paired task keys. The retrieval ledger uses cached signatures keyed by task and seed. Verification compares with the published CSVs and does not overwrite them. Use a different `--csv` path in a new directory for a separate export. Timing can vary between machines, so a fresh measurement should use that option. The raw JSONL files stay local.

With the local ledgers, `--verify` also scores equality of the whole first line after normalizing whitespace and using the same case policy. The resulting 45-task means are 0.547 for CASS, 0.532 for cosine top 1, 0.521 for cosine top 5 and 0.495 for matched z-only. This check rejects extra words on the answer line. If the Round 4 ledger is present, the verifier compares the two repeated conditions against the original queries, predictions and selected skills.

## Exploratory intervention study

This follow-up separates earlier template tokens, query content and decoding. It uses the same 45 tasks and test examples as Table 11. The 14 arms run together in a larger batch to keep comparisons paired. Four of them repeat the original controls. BF16 generation can vary with batch size, so use the repeated controls for these contrasts. The study does not measure latency or provide independent confirmation on fresh tasks.

```bash
# From the published numerical snapshot
python optimization/2026-12-baselines/scope_report.py

# After the data, TO ledger and signature caches above are available
b=optimization/2026-12-baselines
python "$b/scope_probe.py"
python "$b/scope_report.py" --verify "$b"
```

The prompt has the form `Q: {input}\nA:`. T denotes the fixed template tokens before the final colon, C the input content, L the final colon and G the answer tokens during decoding. The attention sink is excluded. The TO position masks are L, TL, TCL, TCLG and LG. The two-layer TO control uses L only at blocks 12 and 16. In the hybrid arms, use TO at earlier positions only (T, C or TC), then keep the original residual update at L in blocks 12 and 16. The hybrid has no generation-time hooks that change activations. The narrow TC arm also restricts the earlier edits to those two blocks. Other TO edits span all 32 blocks. All TO parameters come from the same four leave-one-out contexts and pseudo-labels. The separate CASS and z-only controls do not use TO.

[scope_scores.csv](scope_scores.csv) contains the task-level results per seed. The report checks task identifiers and query counts against [scores.csv](scores.csv), then resamples paired tasks as in Table 11. Each incremental difference is conditional on the earlier positions included in the comparison. Inspect the interaction to see whether adding a decoding-time intervention has the same effect for different prompt masks. These are exploratory comparisons with nominal 95% intervals.
