# CASS

**No Task Is an Island: Training-Free Steering of Unseen Tasks with a Dictionary of Mined Skills**

[Results](#results) · [Check the numbers](#check-the-numbers) · [How CASS works](#how-cass-works) · [Run the experiments](#run-the-experiments) · [Experiment guide](optimization/README.md)

Given `teach → Taught` and `instruct → Instructed`, a model has to infer two operations.
It must form the past tense and capitalize the result. If the next thousand queries
follow the same rule, how often should the model need to read the examples?

CASS (Compositional Adaptive Subspace Steering) uses four examples once to build a
steering direction for a frozen language model. It selects relevant skills from
earlier tasks and uses their activation patterns to refine that direction.
Each steered query then contains **no demonstrations**. On Llama-3.1-8B-Instruct,
the average prompt shrinks from **52.1 to 9.2 tokens**.

<p align="center">
  <img src="figures/fig1_overview.png" width="100%" alt="CASS mines a skill dictionary, selects past tense and capitalization from four examples, and corrects the hidden state at the last prompt token.">
</p>

In this [worked example](assets/cass-overview/compound-case.json), the sparse code assigns
**83.6%** of the weight to past tense and **16.4%** to capitalization. The model receives
`meet` and answers `Met` on the first line. The weights describe how CASS combines the two skills.
The separate **81.5%** in panel (c) is the fraction of the projected correction applied to the hidden state.
These values illustrate the fixed update. Optional calibration uses four folds to
choose one of 12 updates for a task. The self-check in panel (b) makes a separate
decision about whether to steer or use four-shot prompting.

## Results

On Llama-3.1-8B-Instruct, the dictionary correction adds **5.71 percentage points on
15 unseen tasks** and **4.18 points on 10 compound tasks**. Both comparisons use the
same four demonstrations, extraction, scaling, layers and decoding. Routing is off.

| Evaluation | Matched z-only | CASS | Gain in points [95% CI] | CASS + self-check | ICL-4 |
|:--|--:|--:|--:|--:|--:|
| LOTO32 | 0.563 | 0.584 | +2.10 [−1.79, 5.71] | 0.676 | 0.726 |
| LOTO20 | 0.486 | 0.523 | +3.73 [−0.44, 8.20] | 0.596 | 0.646 |
| Novel15 | 0.626 | **0.683** | **+5.71 [1.24, 10.86]** | 0.805 | 0.848 |
| Compound10 | 0.455 | **0.497** | **+4.18 [0.27, 8.45]** | 0.536 | 0.557 |

**What changes across columns?** Matched z-only uses the demonstration direction
with the dictionary's norm scaling. CASS turns on the subspace correction.
The optional self-check chooses between CASS and four-shot prompting once per task
and demonstration draw. It selects ICL-4 for 36% of LOTO32 runs, 28% of LOTO20,
33% of Novel15 and 30% of Compound10. The last column uses ICL-4 on every query.

**Which tasks are unseen?** LOTO32 holds each of the 32 library tasks out in turn.
LOTO20 is the subset that excludes the 12 tasks used to choose model settings.
Novel15 contains tasks outside the library. Compound10 combines two known transformations.
This gives 57 distinct tasks. For a supplementary comparison, we pool the 45 tasks
outside development (LOTO20, Novel15 and Compound10) and weight them equally.
With routing off, mean accuracy rises from **52.57% to 57.06%**, a gain of **4.49 points
[1.90, 7.22]**. The correction helps 29 tasks, ties on 5 and hurts 11.
The earlier product gate scored 0.700 on the 12 development tasks, compared with
0.687 for alignment alone. Both were evaluated on all suites. The
[experiment guide](optimization/README.md) separates these runs and new draws.

With [three new demonstration draws](optimization/2026-12-cycle2/llama31-8b.csv)
on the same 45 tasks and test queries, mean accuracy rises from 52.46% to 56.16%.
The gain is **3.70 points [1.51, 6.07]** over the matched control and
**1.76 points [0.23, 3.31]** over the product gate.

<details>
<summary><strong>Scoring, statistical tests and the oracle reference</strong></summary>

We use three demonstration draws (seeds 20, 21 and 22) and up to 50 test queries per task.
The [scorer](src/cass/evaluate.py) compares the first answer line with the target,
using as many words as the target contains. It strips punctuation and preserves case
for compound tasks. Decoding is greedy with a limit of eight new tokens.

We average seeds within each task and give each task equal weight. Gains use unrounded
scores. The intervals come from 50,000 paired bootstrap draws over tasks. The two-sided
p-values are 0.2679, 0.0816, 0.0092 and 0.0328 in table order.

The own-task oracle has access to a steering vector mined from the target task itself.
CASS recovers a median **96%, 94%, 98% and 99%** of this reference across the four suites.
We compute a ratio for each task with oracle accuracy of at least 0.10 and then take the median.
These percentages measure recovery relative to oracle steering. The table above reports absolute accuracy.

</details>

### Can the four examples choose a better update?

Yes. The [steering command](scripts/27_contextual_steer.py) now defaults to
`--variant auto`. Each example takes a turn as the validation case. CASS uses
the other three to build the update and scores the omitted answer. It selects
the gain, reference and shared coordinate once, then rebuilds the update on all
four examples. Queries still contain no demonstrations.

| Model | Fixed CASS | Calibrated z-only | Calibrated CASS | Gain over fixed CASS in points [95% CI] |
|:--|--:|--:|--:|--:|
| Llama-3.1-8B-Instruct | 56.75% | 55.43% | **58.31%** | +1.57 [0.12, 3.04] |
| Qwen2.5-7B (base) | 41.66% | 45.68% | **46.20%** | +4.54 [2.36, 6.98] |
| Mistral-7B-Instruct-v0.3 | 36.96% | 45.59% | **47.03%** | +10.07 [6.43, 14.15] |

This [follow-up](optimization/2026-12-operator/README.md) reuses the 45 tasks and
queries above with new demonstration seeds 51–53. Every arm steers every query.
The three-model mean gain is **5.39 points [3.74, 7.18]** over the fixed update and
**1.61 [0.91, 2.36]** over independently calibrated z-only. Task bootstrap samples
are shared across models. Differences use unrounded scores.

On these 45 Llama tasks, calibration raises setup from 1,014 to 2,198 input tokens.
The prompt averages 9.0 tokens against 51.2 for ICL-4. About 52 steered queries cover
the calibrated setup, compared with about 24 for `--variant cass`. The fixed update
is still used for the main results and routing experiments.

### When does steering save prompt tokens?

A steered query averages **9.2 prompt tokens**, compared with **52.1** for ICL-4.
Four-example adaptation uses 24 prompted inputs and four bare queries, about 1,029
input tokens once per task. The cached check adds 202 tokens.

| Serving policy | Approximate queries per task to break even against ICL-4 |
|:--|--:|
| Always steer | 24 |
| Use the cached check and steer this task | 29 |
| Rebuild signatures for a strict check and steer this task | 46 |
| Cached check across LOTO32, including tasks routed to ICL-4 | 47 |
| Strict check across LOTO32, including tasks routed to ICL-4 | 89 |

The first three rows use average prompt lengths across all 57 tasks. The last two
sum the setup cost of every LOTO32 task and count savings only on steered queries.
On LOTO32, rebuilding signatures changes accuracy from 0.676 to 0.703 and the
share of tasks sent to ICL-4 from 36% to 44%.
These are [input-token estimates](optimization/2026-11-v2/token_costs.json). With prefix caching, measured latency was comparable
to ICL-4. The best-supported use case is a repeated short mapping such as inflection,
label translation or entity lookup.

## Check the numbers

From a fresh checkout, the following commands reproduce the table statistics and the
compound support comparison on CPU. They use the included
[per-seed scores](optimization/2026-11-round4/scores.csv) and
[support scores](optimization/2026-11-round5/support_scores.csv).
You can run these checks without model weights, task downloads or API credentials.

```bash
python -m pip install numpy pandas
python scripts/26_report.py
python optimization/2026-11-round5/round5_analyze.py support_snapshot
python optimization/2026-12-cycle2/analyze.py
python optimization/2026-12-operator/evaluate_calibration.py
```

The first command after installation prints suite means, routing shares, oracle recovery
and paired intervals. The second checks how the choice of skills affects compound tasks.
The third checks the new draws, strict routing, extra tasks and model comparisons.
The fourth verifies per-task choices and recomputes paired intervals for calibration.
The [experiment guide](optimization/README.md) maps each score to its source and explains
how to rebuild the summaries from local predictions.

## How CASS works

### 1. Mine skills once per model

For each known task, compare 100 pairs of prompts. Each pair asks the same question
with ten demonstrations and with none. All 496 pairs of task anchors initially have
positive cosine similarity. Removing one shared direction at each layer reveals
which tasks are related. Median similarity falls from 0.64 to 0.25 within families
and from 0.46 to −0.17 across families.

<p align="center">
  <img src="figures/fig2_skills.png" width="100%" alt="Map of mined vectors with unseen tasks beside related skills, similarity of each vector to its own and the nearest other skill, and pairwise skill similarity before and after removing the shared direction.">
</p>

Diamonds in panel (a) are four-example signatures of the 25 novel and compound tasks.
Many land beside related skills.

Each dictionary entry stores a low-rank basis, a mean contrast (the anchor), and a
reference state from prompts with demonstrations. We keep the fewest singular
directions needed to capture 90% of the contrast energy, capped at 16 per layer.

### 2. Identify the relevant skills from four examples

Take each input in turn and compare its hidden state with and without the other three
examples. Average over six shuffled orders, remove the shared direction and stack
the layer signatures into $z$. A [rank-weighted group LASSO](optimization/2026-09-27-night/fast_solver.py)
selects up to five skills. Their bases define a joint projector $P$, and their weights
give a reference state $\mu^+$ and an anchor $\mu^\Delta$.

### 3. Apply the correction at prefill

The fixed update rescales $z$ to the weighted mean anchor norm to obtain $d$. On Llama-3.1-8B,
it updates the last prompt token at layers 12 and 16.

$$
b = h + 1.5d, \qquad
h' = b + \alpha P(\mu^+ - b), \qquad
\alpha = \max(0, \cos(z, \mu^\Delta)).
$$

The first step carries the new task's direction. The second moves the state toward
the reference within the selected span. Components outside that span stay intact.

<p align="center">
  <img src="figures/fig5_hidden_states.png" width="100%" alt="Hidden states of all tasks, one compound task inside and outside the selected span, and progress and drift relative to four-shot prompting.">
</p>

Eight layers after the last edit, CASS drifts less than matched z-only (median 0.54
against 0.67) and makes slightly less progress toward ICL-4 (0.66 against 0.74).
The net effect brings states closer to ICL-4 on 55 of 57 tasks.

The [operator](optimization/2026-11-round4/round4_gpu.py) runs during prompt processing,
and decoding proceeds without further injections.

The [calibrated update](src/cass/self_calibration.py) selects a step multiplier of
1, 1.5 or 2. It can replace the reference by $\mu^+-\mu^\Delta+d$ and restore
the shared coordinate to the mean observed on the prompted examples. This last
operation can change a coordinate outside the skill span. All selection happens
before the first serving query.

### 4. Optionally check whether to use prompting

For each demonstration, CASS compares steering with three-shot prompting on that input.
It reuses the other three cached signatures for the steering check. If prompting answers
more of the four examples correctly, all queries for that task use ICL-4. Ties go to steering.
Each cached signature was computed with the example being scored in its context.
The [strict check](optimization/2026-12-cycle2/strict_check.py) rebuilds all three signatures
without that pair. Both policies keep test queries separate.

## What does the dictionary contribute?

| Question | Evidence on Llama-3.1-8B |
|:--|:--|
| Does removing the shared direction help? | Novel15 accuracy rises from 0.630 to **0.683**. Removing a random direction gives 0.628. |
| Can the dictionary supply the whole steering direction? | On LOTO32, reconstruction alone scores 0.264, the matched demonstration direction scores 0.563, and CASS scores **0.584**. |
| Does skill selection affect the output? | On the eight compounds with matched controls, accuracy is **0.600** with inferred skills and **0.161** with incorrect skills matched for rank, count and coherence. |

The sparse code selects both known constituents in **23 of 30** compound task and seed
combinations. Across all ten tasks, inferred support scores 0.497, forcing the two named
constituents scores 0.461, and random pairs score 0.446. The eight-task intervention
changes only the reference term, holding the projected demonstration step and gate
fixed. The ten-task comparison against z-only measures
the added value of the correction.

<details>
<summary><strong>Per-task results, ablations and model transfer</strong></summary>

<p align="center">
  <img src="figures/fig3_results.png" width="48%" alt="CASS against matched z-only on each task, followed by suite averages.">
  <img src="figures/fig4_compound.png" width="48%" alt="Share of code weight on the base, modifier and other skills for compound tasks, and accuracy as the library grows to 256 skills.">
</p>

<p align="center">
  <img src="figures/figA_ablation_intervals.png" width="48%" alt="Accuracy change for each ablation relative to CASS.">
  <img src="figures/figA_cross_model.png" width="48%" alt="Fixed and calibrated updates with and without the dictionary correction across language models.">
</p>

The demonstration direction transfers to Qwen3-4B, Qwen3-8B and Llama-3.2-3B.
With the correction scale chosen on development tasks, the additional gains on their
held-out suites are about one point or less. See the
[per-model results](optimization/2026-11-round5/xmodel_final.json).

Two [additional checkpoints](optimization/2026-12-cycle2/README.md) use the same
45 non-development tasks. Changing the layer pair raises Qwen2.5-7B's z-only
accuracy from 0.115 to 0.401. The calibrated correction adds 0.52 points and 0.84
on new draws. On Mistral-7B-Instruct-v0.3 the changes are 0.00 and 0.20 points.
The 12 [additional tasks](optimization/2026-12-cycle2/applications.csv) use separate
metrics for short mappings, classification and entity extraction.

On [six multi-word tasks](optimization/2026-11-round2/multitoken.csv), the first-round
operator scores 0.108 exact match and ICL-4 scores 0.722.

</details>

## Run the experiments

Run these commands from the repository root in a Python 3.10 environment.
Generation uses a CUDA GPU with BF16 support and a local copy of Llama-3.1-8B-Instruct.
The [model configuration](src/cass/config.py) looks for
`$CASS_MODELS_DIR/Llama-3.1-8B-Instruct/`. The default parent directory is `~/models`.

```bash
python -m pip install "torch==2.8.*" "transformers==4.57.*" numpy pandas scipy
export CASS_MODELS_DIR="$HOME/models"
export HF_HUB_OFFLINE=1
```

The 32 library tasks use the dataset from Todd et al.'s
[Function Vectors](https://github.com/ericwtodd/function_vectors).
For a new checkout, place the dataset at the revision used in our experiments.

```bash
git clone https://github.com/ericwtodd/function_vectors.git third_party/function_vectors
git -C third_party/function_vectors checkout fb9eac7b6dc707ea1475a717379916007fe448d5
```

The [15 novel tasks](data/synthetic/) are included. The
[10 compound tasks](src/cass/compound.py) are built from the library data.
No synthesis API is needed to run the evaluation.

```bash
# Mine the activation dictionary inputs and cache demonstration signatures.
python optimization/2026-11-v2/mine_llama.py

# Select one update from four examples and reuse it for these queries.
python scripts/27_contextual_steer.py --task country-capital --query France --query Japan

# Evaluate CASS and its matched control, then run the self-check and ICL-4.
python optimization/2026-11-round4/round4_gpu.py confirm
python optimization/2026-11-round4/round4_gpu.py route
python scripts/26_report.py --from-ledgers
```

The runners resume by task, seed and configuration. A new run writes local predictions
and leaves the published scores intact. To rerun the compound intervention, layer sweeps
or other model families, follow the [experiment guide](optimization/README.md).

## Repository map

| Path | Contents |
|:--|:--|
| [src/cass/](src/cass/) | Task splits, model hooks, dictionaries, sparse solvers and answer scoring |
| [optimization/](optimization/) | Experiment drivers, paired analyses and per-task scores for the revised method |
| [scripts/](scripts/) | Original pipeline (01–20), figure tools (22–25) and the results report (26) |
| [assets/cass-overview/](assets/cass-overview/) | Editable diagram source, measured anchor similarities and the worked example |
| [figures/](figures/) | Figures rendered from the paper |
| [results/](results/) | Archived results from the original pipeline |

The manuscript and response letter are kept outside the public repository during double-blind review.
