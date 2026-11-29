<p align="center">
  <img src="assets/pr.png" alt="CASS — compose skills for unseen tasks" width="62%">
</p>

# CASS: Compositional Adaptive Subspace Steering

**No Task Is an Island: Training-Free Steering of Unseen Tasks with a Dictionary
of Mined Skills** (KDD 2027 resubmission; the manuscript is kept out of this
public repository during double-blind review)

A recurring task can be specified with four examples yet run on thousands of
inputs. CASS mines the activation patterns of earlier tasks into a reusable
*skill dictionary* and uses it to steer a frozen LLM on a **new** task from
k = 4 demonstrations, serving every query at **zero-shot prompt length** and
with **no training**.

<p align="center">
  <img src="figures/fig1_overview.png" width="100%"
       alt="CASS overview: mining the dictionary, coding a new task, and the steering operator">
</p>

<sub><b>Figure 1.</b> (a) Each skill is mined from 100 query-matched prompt pairs;
the heatmaps show task-anchor cosines before and after removing the shared
direction, with five families outlined (knowledge, linguistic, translation,
algorithmic, selection). (b) Four demonstrations of a compound task select
past tense (83.6%) and capitalization (16.4%). (c) The operator adds the
demonstration direction γd (pink) and then a gated correction toward the
selected skills' reference state within their span (blue), at the last prompt
token of layers 12 and 16.</sub>

---

## Background and problem

Production LLM workloads contain many small recurring tasks: normalizing a
field, translating a label set, mapping an entity to an attribute, or picking
an item from a list. In-context learning (ICL) serves them by prepending the
demonstrations to *every* query. Activation steering (task / function
vectors, in-context vectors) removes that cost by compressing the
demonstrations into a residual-stream update. But the long-tail case is not
covered well: a task **no library contains**, arriving with k ≤ 4 examples.

- A vector estimated from four demonstrations is noisy: dictionary-free
  steering tuned over 552 configurations reaches 0.519 on held-out tasks,
  against 0.655 for the same operator with the task's own vector mined from
  100 prompts.
- Vectors of earlier tasks sit unused, and the obvious reuse fails:
  averaging the library gives 0.059, nearest-skill retrieval 0.203.

**Question.** Can a library of steering vectors mined from known tasks make
few-shot steering of an unseen task more reliable, without any training?

## Discovering skill structure

We first treat a model's steering vectors as data (32 tasks, five families,
Llama-3.1-8B, layers 12 and 16). Four observations each become a design
element of CASS.

| # | observation | evidence | design implication |
|---|---|---|---|
| 1 | **A shared direction hides task identity** | all 496 anchor pairs have positive cosine (median 0.48); removing the top direction drops within-family cosine 0.64 → 0.25 and cross-family 0.46 → −0.17; LOTO32 accuracy 0.492 → 0.575 (p < 0.001), a random direction does nothing | remove exactly one shared direction (r₀ = 1) |
| 2 | **Skills are low-rank and form family blocks** | top-16 directions keep 86.5% / 85.4% of contrast energy (width 4096); median block coherence 0.74 within vs 0.51 across families | code whole subspaces (group sparsity) with rank weights |
| 3 | **Unseen tasks lie beside related skills** | 62% of selected skills share the target's family (chance 0.20); 77% of compound supports contain both constituents | code a new task's signature over the dictionary |
| 4 | **A task-specific remainder stays outside the dictionary** | coding residual ρ ≈ 0.59 (LOTO) / 0.74 (Novel); reconstruction-only steering reaches just 0.264 | keep the demonstrations' direction; the dictionary only *corrects* it |

<p align="center">
  <img src="figures/fig2_shared_direction.png" width="55%"
       alt="Skill-pair anchor cosines before vs after removing the shared direction">
</p>

<sub><b>Figure 2.</b> Each point is a pair of library skills, placed by anchor
cosine before (x) and after (y) removing the shared direction. Pink pairs share
a family, blue pairs do not, diamonds are medians. Every pair is positive
before removal; afterwards the two groups split around zero.</sub>

<p align="center">
  <img src="figures/fig3_skill_atlas.png" width="100%"
       alt="UMAP of skills, compound tasks between constituents, own-skill margin per layer">
</p>

<sub><b>Figure 3.</b> (a) UMAP of layer-16 context contrasts after shared-direction
removal: skills cluster by family and unseen tasks land beside related
skills. (b) Compound-task demonstrations lie near the mixture path between
their base skill A and modifier B. (c) The own-skill margin per layer is
near zero before layer 8 and positive afterwards; pink rows are the injection
layers.</sub>

## Method

1. **Mine the dictionary (once per model).** For each library task, collect
   100 context contrasts h(p⁺) − h(p^∅) at layers {12, 16}. Remove the
   rank-1 shared subspace U₀ and store a low-rank basis U_t (90% energy,
   r_t ≤ 16), the anchor μ_t^Δ, and the clean-context state μ_t^+.
   The dictionary is under 30 MB.
2. **Extract a signature (once per task).** From k = 4 demonstrations,
   hold out each input in turn and present the rest in six reshuffled
   orders. This yields per-demonstration contrasts z_j and the signature
   z = mean_j z_j.
3. **Sparse coding.** Rank-weighted group LASSO

   $$\hat c=\arg\min_c \tfrac12\Big\lVert z-\sum_t U_t c_t\Big\rVert_2^2+\lambda\sum_t\sqrt{r_t}\,\lVert c_t\rVert_2$$

   solved by block coordinate descent along a 20-point λ path, with at most
   s_max = 5 active skills (milliseconds on CPU). It outputs the support Ŝ,
   the weights w_t, and the residual ρ.
4. **Contextual steering operator.** At the last prompt token of each
   injection layer,

   $$F(h)=b+\alpha\,P_{\hat S}\big(\mu^+-b\big),\qquad b=h+\gamma d$$

   where d is the signature rescaled to the selected anchors' norm and
   γ = 1.5. The gain α = a·g is the product of an *agreement gate* (how much
   the demonstrations disagree) and an *alignment gate* (whether the code
   points along z). The demonstrations' component outside the selected span is
   always kept.
5. **Residual routing.** ρ is known before serving any query. Tasks with
   ρ > 0.7 can be routed to 4-shot ICL.

Two propositions (in the paper) give weighted support-recovery conditions for
the group LASSO and show that the operator is non-expansive, with an additive
perturbation bound for the injected state.

## Main results

Llama-3.1-8B-Instruct, k = 4, seeds 20/21/22 with fresh demonstrations.
The design was frozen on 12 development targets; **LOTO20** excludes them.
Accuracy is first-words exact match (case-sensitive on compounds).
"Recovery" is the median per-task accuracy relative to own-task oracle steering.

| group | method | prompt | LOTO32 | LOTO20 | Novel15 | Compound10 | recovery (L32/L20/N15/C10) |
|---|---|---|---|---|---|---|---|
| prompting | zero-shot | 0 | 0.054 | 0.070 | 0.049 | 0.000 | – |
| | ICL-1 | 1 | 0.553 | 0.479 | 0.616 | 0.305 | – |
| | ICL-4 | 4 | 0.726 | 0.646 | 0.848 | 0.557 | – |
| library only | naive average | 0 | 0.059 | 0.079 | 0.049 | 0.000 | 0.01 / 0.02 / 0.00 / 0.00 |
| | nearest-skill retrieval | 0 | 0.203 | 0.226 | 0.210 | 0.105 | 0.15 / 0.30 / 0.08 / 0.00 |
| | reconstruction only | 0 | 0.264 | 0.265 | 0.222 | 0.246 | 0.39 / 0.36 / 0.19 / 0.11 |
| demonstrations | ICV top-PC | 0 | 0.561 | 0.485 | 0.630 | 0.455 | 0.91 / 0.90 / 0.95 / 0.90 |
| | task-vector replacement | 0 | 0.539 | 0.507 | 0.659 | 0.457 | 0.86 / 0.86 / 0.96 / 0.86 |
| | dictionary-free (tuned, 552 configs) | 0 | 0.519 | 0.437 | 0.590 | 0.299 | 0.84 / 0.81 / 0.88 / 0.40 |
| original submission | steering only | 0 | 0.389 | 0.313 | 0.377 | 0.144 | 0.67 / 0.65 / 0.43 / 0.09 |
| ours | z-only (α = 0) | 0 | 0.564 | 0.487 | 0.629 | 0.454 | 0.91 / 0.88 / 0.95 / 0.89 |
| | **CASS** | **0** | **0.576** | **0.502** | **0.655** | **0.469** | **0.94 / 0.97 / 0.97 / 0.92** |
| | CASS + routing (ρ > 0.7) | mixed | 0.605 | 0.508 | 0.788 | 0.477 | ICL share 0.25 / 0.15 / 0.60 / 0.20 |
| reference | own-task oracle | 0 | 0.655 | 0.592 | 0.671 | 0.534 | 1 |

<p align="center">
  <img src="figures/fig4_results.png" width="55%"
       alt="Per-task accuracy between zero-shot and ICL-4, and suite means">
</p>

<sub><b>Figure 4.</b> (a) Per-task accuracy: the blue segment joins zero-shot and
ICL-4, pink dots are CASS, open circles are the original steering method.
(b) Suite means for the tuned dictionary-free baseline, z-only, and CASS,
alongside zero-shot and prompting references.</sub>

**Highlights**

- **Oracle-level steering without demonstrations in the prompt:** median
  recovery 0.92–0.97 across suites; 18.7–32.6 points above the original
  submission's steering.
- **The correction is measured, not assumed:** with extraction and scaling
  fixed, the dictionary correction adds +1.23 / +1.50 / +2.65 / +1.50 points
  (LOTO32 / LOTO20 / Novel15 / Compound10). All paired 95% intervals exclude
  zero in confirmation. CASS is +5.72 (LOTO32) and +17.09 (Compound10) points
  over the independently tuned dictionary-free baseline.
- **Shared-direction removal matters most:** r₀ = 0 costs 0.083 on LOTO32,
  a random rank-1 direction is equally bad, and r₀ ≥ 4 hurts.
- **The dictionary keeps multi-layer injection coherent:** its gain is 0 at a
  single layer, +0.014–0.024 at {12, 16}, and +0.034–0.048 at three layers.
- **The selected skills matter:** on compounds, swapping the support for
  wrong skills matched in rank, size, and coherence costs 2.9 points
  (95% CI [1.4, 4.3]). Constituent recall stays at 0.883 with 224 added
  distractor skills.
- **Cost:** adaptation is about 2,022 prompt tokens once per task, and
  serving uses 9.2 instead of 52.1 prompt tokens per query, so CASS breaks
  even after about **47 queries per task**. One-time adaptation takes
  0.17–0.41 s on an RTX 5090.

<p align="center">
  <img src="figures/fig5_compound.png" width="100%"
       alt="Compound-task skill selection and accuracy with 32 vs 256 skills">
</p>

<sub><b>Figure 5.</b> (a) For each compound task, the skills selected across seeds.
Pink links go to true constituents and blue links to other skills; bubble
area is constituent recall. (b) Per-task accuracy with the 32-skill bank vs a
256-skill bank. Points near the diagonal mean bank size barely matters.</sub>

<p align="center">
  <img src="figures/fig6_hidden_states.png" width="55%"
       alt="Layer-24 hidden states: CASS moves zero-shot states toward ICL-4">
</p>

<sub><b>Figure 6.</b> Hidden-state effect at layer 24, eight layers past the last
injection, on the 25 novel and compound tasks. (a) CASS moves each task's
zero-shot states toward its own ICL-4 position. (b) Per-task progress along
the zero-shot → ICL-4 shift: CASS gets closer than the original steering on
almost every task.</sub>

### Ablations, sensitivity and transfer

| ablation (LOTO32 / Novel15) | accuracy |
|---|---|
| CASS (ablation run) | 0.575 / 0.655 |
| projection only (γ = 0) | 0.092 / 0.061 |
| no shared-direction removal (r₀ = 0) | 0.492 / 0.535 |
| random rank-1 removal | 0.491 / 0.536 |
| r₀ = 8 | 0.354 / 0.326 |
| OMP / simplex / least-squares solver | 0.574 / 0.575 / 0.567 (LOTO32) |

| k (demonstrations) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| CASS, LOTO32 | 0.279 | 0.457 | **0.576** | 0.621 |
| ICL-k, LOTO32 | 0.553 | 0.650 | 0.726 | 0.752 |
| prompt tokens to break even | 23 | 23 | 47 | 95 |

**Cross-model.** With only a per-model layer-pair choice, CASS reaches 0.376
on Qwen3-4B (oracle 0.405), 0.436 on Qwen3-8B (0.416) and 0.381 on
Llama-3.2-3B (0.431). On high-headroom tasks the mean correction gain is
+1.5 points over 52 model–task pairs (95% CI [−0.2, 3.0]).

<p align="center">
  <img src="figures/figA_cross_model.png" width="48%" alt="Cross-model transfer">
  <img src="figures/figA_ablation_intervals.png" width="48%" alt="Paired ablation intervals">
</p>

<sub><b>Left:</b> each row spans zero-shot to ICL-4. Open circles are z-only,
pink dots CASS, and diamonds the own-task oracle. <b>Right:</b> paired accuracy
differences of every ablation against CASS (bar: mean over tasks, line: 95%
bootstrap interval).</sub>

## Limitations

Best supported for recurring **short mappings** (translation, inflection,
entity lookup, formatting). On six multi-word tasks, CASS and the oracle both
reach 0.108 exact match vs 0.722 for ICL-4. The layer pair and gain are chosen
once per model on development tasks. The residual measures dictionary
coverage, and its value for routing depends on the task distribution.
Absolute accuracy trails ICL-4 by 8.8–19.3 points: CASS is a cost–quality tier
below prompting, not a replacement.

## Repository layout

```
figures/      README figures, rendered from the paper's vector figures
assets/       README banner; cass-overview/ sources for Figure 1
src/cass/     library: tasks, models (hooked LM), extract, dictionary,
              solver (group LASSO), steer, pipeline, compound, zcache, evaluate
scripts/      original-submission pipeline 01–20 and the figure scripts 22–25
optimization/ revised-method experiments (dated; see optimization/README.md)
  2026-09-27-night/       frozen operator code and confirmation ledgers
  2026-10-09-*/           confirmation, layer controls, neural-basis ablations
  2026-11-v2/             main table, ablations, k / layer sweeps, Qwen3-4B
  2026-11-round2/         library-size sweep, Qwen3-8B, Llama-3.2-3B, multi-token
rebuttal/     evidence reports from the first review cycle
results/      per-model CSVs/JSON of the original pipeline
third_party/  Todd et al. function_vectors task data (not versioned)
```

## Reproducing

**Setup.** Python 3.10, PyTorch ≥ 2.8, transformers 4.57, one 24–32 GB GPU.
Model weights are loaded locally (`src/cass/config.py`, `CASS_MODELS_DIR`,
`HF_HUB_OFFLINE=1`). Task data comes from the Todd et al. `function_vectors`
repository in `third_party/`. An OpenAI-compatible endpoint in `.env` (see
`.env.example`) is needed **only** to synthesize the novel tasks and for the
failure judge. The method itself never calls an API.

**1. Data, activations and original pipeline** (`scripts/01`–`20`, each step
resumable and reading `results/<model>/`):

```bash
python scripts/01_extract_and_baselines.py llama31-8b   # activations + ZS/ICL baselines
python scripts/03_build_dictionary.py      llama31-8b   # dictionary + diagnostics
python scripts/07_synthesize_tasks.py                   # Novel15 task data (API, data only)
# 04–17: experiments of the original submission (kept for the comparison rows)
```

**2. Revised method (paper tables)**, run from the dated directories. Each
group writes a resumable JSONL ledger:

```bash
cd optimization/2026-11-v2
python mine_llama.py                          # null-contrast activations, k ∈ {1,2,4,8} signatures
python run_llama.py e1                        # Table 2 rows (baselines, z-only, CASS, oracle)
for g in e2misc shared layers kcurve; do python run_llama.py $g; done   # Tables 3–4
python e3_models.py qwen3-4b                  # cross-model (layer pair chosen on dev tasks)
python token_costs.py                         # prompt-token accounting
python analyze_v2.py                          # -> analysis_v2.json, RESULTS_tables.md

cd ../2026-11-round2
python e3_round2.py qwen3-8b                  # also: llama32-3b-it
python libsize.py                             # library-size sweep
python make_multitoken_data.py && python multitoken.py
python analyze_round2.py
```

**3. Figures** (CPU only; `paper/` is a local, unversioned directory):

```bash
python scripts/22_fig_cache.py && python scripts/24_geometry_cache.py   # figure caches
python scripts/23_figs.py                  # paper/figures/*.pdf (all, or by name)
python scripts/25_readme_figures.py        # README PNGs in figures/
```

Accuracies are task means over seeds 20/21/22. Intervals are paired task
bootstraps with 50,000 draws. Raw generation ledgers (`*.jsonl`) and activation
caches are kept in the artifact archive rather than in Git, so every number can
be re-scored offline.
