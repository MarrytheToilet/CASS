<h1 align="center">CASS</h1>
<p align="center"><b>Compositional Adaptive Subspace Steering</b></p>
<p align="center">
  <em>No Task Is an Island: Training-Free Steering of Unseen Tasks with a Dictionary of Mined Skills</em>
</p>
<p align="center">
  <a href="optimization/2026-12-skill-to/paper.md">Experiment guide</a>
</p>

**CASS helps a language model reuse familiar skills on new tasks.** It builds a skill dictionary from the model's activations on past tasks. Given four examples of a new task, CASS uses the dictionary to choose how to steer the model. It makes that choice once, without training. Each new query then needs only the input.

## From answering geography questions to building an index

Ask for the capital of Armenia and the answer is **Yerevan**. Now suppose you want to file each country under the first letter of its capital. The same lookup still helps. This time, another skill reads the city name and returns its first letter.

Here are the four examples CASS receives and one new query.

| Mali | Benin | United Kingdom | Tajikistan | Armenia |
|:---:|:---:|:---:|:---:|:---:|
| `b` | `p` | `l` | `d` | **?** |

Llama-3.1-8B names **96%** of capitals correctly and takes the right initial of every word we tested. Yet with four examples in the prompt, it files only **20%** of countries correctly. The order matters. Taking the initial of Armenia first would leave just `a` for the capital lookup.

CASS tests the stored skills on the four examples. Looking up each capital and then taking its initial reproduces all four letters, starting with `Mali → Bamako → b`. CASS reuses that sequence for new countries, so **`Armenia → Yerevan → y`**. Accuracy on this task reaches **98%**.

<p align="center">
  <a href="figures/fig1_overview.png"><img src="figures/fig1_overview.png" width="100%" alt="CASS builds a skill library, checks direct steering on four examples, then tests candidate programs and reuses the capital lookup followed by initial extraction."></a>
  <br>
  <sub><a href="assets/cass-overview/compound-case.json">Recorded example</a> &nbsp;·&nbsp; <a href="assets/cass-overview/tikz/path-scores.csv">Candidate scores</a> &nbsp;·&nbsp; <a href="assets/cass-overview/tikz/README.md">Diagram source</a></sub>
</p>

## How CASS works

**1. Store a way to find each skill and a way to run it.** For each of 32 historical tasks, compare the model's hidden states with and without demonstrations. Remove the strongest shared direction at layers 12 and 16, then fit a small subspace to the remaining differences. Retrieval uses these subspaces. Execution uses attention operators mined from the same tasks across the model's layers. [Build the library](optimization/2026-12-skill-to/clean_bank.py)

**2. Try one call first.** CASS uses the average effect of past examples in the dictionary to calibrate steering on the new task. It holds out each example in turn, predicts its answer from the other three and chooses among 12 calibration settings. If at least three held-out answers have mean token loss below `log(2)`, CASS keeps this direct approach and skips the search for individual skills. [Calibration](optimization/2026-12-skill-to/adaptive.py) · [Confidence check](optimization/2026-12-skill-to/confidence.py)

**3. Retrieve the last step. Find the first by execution.** Sparse coding proposes up to five final skills. For each, CASS tests the skill alone and after every other eligible skill. A program must match at least three demonstrations and beat the direct operator's loss. CASS picks the lowest-loss qualifying program or keeps the direct operator if none qualifies. The choice is made once per task. [Search and execution](optimization/2026-12-skill-to/chain.py) · [Inference API](optimization/2026-12-skill-to/chain_steer.py)

> **Why leave the first step open?** On the antonym-initial task, retrieval found the letter operation and missed the antonym lookup on all three draws. Restricting both steps to the shortlist scored 3.33%. Letting the model try `eternal → temporary → T` raised accuracy to 74.00%. [Inspect the paired decisions](optimization/2026-12-skill-to/paper_scores_paths.csv)

## Results

We hold the queries fixed and draw four new demonstrations per task three times (seeds 81–83). **All 45** combines 20 held-out library tasks, 15 new mappings and 10 two-step tasks. Each task has equal weight. **Compound10** isolates the ten two-step tasks. Scores are accuracy in percent.

| Model | Tasks | Task Operator | Direct | CASS | Four-shot ICL |
|:---|:---|---:|---:|---:|---:|
| [Llama-3.1-8B-Instruct](optimization/2026-12-skill-to/paper_scores_llama.csv) | All 45 | 65.76 | 67.37 | **71.41** | 70.27 |
| | Compound10 | 57.20 | 57.23 | **75.45** | 59.33 |
| [Llama-3.2-3B-Instruct](optimization/2026-12-skill-to/paper_scores_small.csv) | All 45 | 58.64 | 61.96 | **67.83** | 63.00 |
| | Compound10 | 51.96 | 55.18 | **73.98** | 54.30 |
| [Qwen3-4B](optimization/2026-12-skill-to/paper_scores_qwen.csv) | All 45 | 57.22 | 59.98 | 62.09 | **62.90** |
| | Compound10 | 49.14 | 51.59 | **62.12** | 54.63 |

**Direct** calibrates with the library mean and never searches. Comparing it with CASS isolates the added search. On Llama-3.1-8B, three compound tasks account for the entire net gain of **18.22 points** on Compound10. Across all 45 tasks, CASS gains 5.66 points over Task Operator, with 25 wins, 11 ties and 9 losses. Four-shot ICL leads overall on Qwen3. [Paired statistics](optimization/2026-12-skill-to/paper_stats.json)

<p align="center">
  <a href="figures/fig3_results.png"><img src="figures/fig3_results.png" width="48%" alt="Each dot compares CASS and Task Operator on one task. The grouped bars show where search helps."></a>
  <a href="figures/figA_cross_model.png"><img src="figures/figA_cross_model.png" width="48%" alt="Across the three backbones the largest gains over Direct occur on Compound10."></a>
</p>

### Does the order matter?

In the first two columns, the model sees four examples and chooses how to answer. In the last two, we supply both skill identities and always make two calls. Reversing them isolates the effect of order. [Fixed-pair scores](optimization/2026-12-skill-to/chain_order.csv) · [Additional combinations](optimization/2026-12-skill-to/chain_extra.csv)

| Llama-3.1-8B | Direct | CASS | Given pair, in order | Given pair, reversed |
|:---|---:|---:|---:|---:|
| Original 10 pairs | 57.23 | **75.45** | 79.44 | 17.75 |
| 12 new combinations | 35.56 | **55.56** | 67.17 | 6.17 |

<details>
<summary><b>Search budget, serving cost and diagnostics</b></summary>

Of 135 task decisions on Llama-3.1-8B, 66 triggered search and 13 selected two calls. With the same 66 searches, CASS evaluated 8,855 paths versus 65,253 for exhaustive search. Compound10 accuracy was 75.45% versus 76.04%. [Search controls](optimization/2026-12-skill-to/paper_scores_full.csv)

CASS averaged 9.72 input tokens per query, including the second call, versus 51.53 for ICL-4. A shorter prompt can still take longer. A batch of 16 capital initials took 533 ms with CASS and 269 ms with uncached ICL-4 on an A800. [Measurements](optimization/2026-12-skill-to/paper_cost.json)

![Projection separates skill families and increases the median similarity gap to the nearest competing skill.](figures/fig2_skills.png)

![The last call for capital initials reads a city. Its state differs from Task Operator both inside and outside the initial-extraction subspace.](figures/fig5_hidden_states.png)

[Retrieval weights and library size](figures/fig4_compound.png) · [Six-draw ablations](figures/figA_ablation_intervals.png) · [Application probes](optimization/2026-12-skill-to/paper_scores_apps.csv)

</details>

## Rebuild the tables

Run from the repository root with Python 3.10–3.12. This route reads the included scores and compact measurements. It needs no GPU, model weights, API keys or TeX installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/28_paper.py --tables-only
```

Open **`paper/results.md`** for the scores above and the gain over Task Operator in percentage points. The script also writes the LaTeX rows for all 13 tables under `paper/tables/` and rebuilds [paper_stats.json](optimization/2026-12-skill-to/paper_stats.json). The [table index](optimization/2026-12-skill-to/paper.md#table-index) maps each table to its inputs and outputs.

```bash
# Rebuild tables and plots from the released measurements.
python scripts/28_paper.py
```

Figures 2–6 are saved under `paper/figures/`, with PNG previews in `figures/`. The [optional overview build](optimization/2026-12-skill-to/paper.md#figures) adds Figure 1 and an editable slide.

## Run the experiments

The full route runs inference, verifies individual predictions, then rebuilds the tables and plots. Start in a **fresh checkout** so cached predictions from an earlier experiment cannot be reused. The runners write results inside the checkout. Use a BF16-capable CUDA GPU and install a CUDA-compatible PyTorch build first. We used an A800 with 80 GB of memory.

### 1. Prepare the data and models

```bash
python -m pip install -r requirements-gpu.txt
git clone https://github.com/ericwtodd/function_vectors.git third_party/function_vectors
git -C third_party/function_vectors checkout fb9eac7b6dc707ea1475a717379916007fe448d5
export CASS_MODELS_DIR="$HOME/models"
```

Put each model's weights, tokenizer and configuration in its own directory under `CASS_MODELS_DIR`. Obtain access under the respective model licenses. The 15 [new mappings](data/synthetic/) are included. The code constructs [compound targets](src/cass/compound.py) from the historical data.

| Model weights | Local directory |
|---|---|
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | `Llama-3.1-8B-Instruct/` |
| [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | `Llama-3.2-3B-Instruct/` |
| [Qwen3 4B](https://huggingface.co/Qwen/Qwen3-4B) | `Qwen3-4B/` |

### 2. Try one task

With only Llama-3.1-8B-Instruct installed, build the library once and pass a [four-example JSON job](optimization/2026-12-skill-to/chain_example.json) to the runner. It prints the held-out losses, candidate endpoints, selected path and generated answers. Use `--guard` to reproduce the paper's confidence rule.

```bash
python scripts/reproduce.py --stage bank
python optimization/2026-12-skill-to/chain_steer.py optimization/2026-12-skill-to/chain_example.json --guard
```

### 3. Run the full study

```bash
python scripts/reproduce.py --dry-run
python scripts/reproduce.py --check
python scripts/reproduce.py
```

The runner builds each model's library, runs the controls and ordered pairs, measures retrieval and latency, and verifies the prediction records before producing `paper/results.md`. Keep the GPU idle during timing. For stage-by-stage commands, resume behavior and expected counts, see the [full experiment guide](optimization/2026-12-skill-to/paper.md#full-experiment-run).

[Source code](src/cass/) · [Current experiment scripts](optimization/2026-12-skill-to/) · [Earlier experiments](optimization/README.md) · [Task Operator implementation](https://github.com/gzxiong/task_operator/tree/590464fdb62c5de6b93760cd3aa65a4f95070bb6)
