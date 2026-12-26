# Executing retrieved skills in order

This study uses Llama-3.1-8B-Instruct. It extends the [adaptive attention operator](adaptive.md) with a choice between one and two model calls. The original two-layer CASS remains a separate method. No model weights are changed. The unit of adaptation is a task with four labeled examples.

## Results

On the original 45 tasks, executing retrieved operators in sequence raised the mean from 68.05% for the direct adaptive operator to **71.73%**. The secondary confidence rule raised it to **72.31%**. The latter exceeded the matched four-example TO result by **7.45 points [3.02, 12.94]** and the direct baseline by **4.26 points [0.46, 9.30]**. The difference from TO on complete first lines was 7.22 points [2.83, 12.71].

| Method | LOTO20 | Novel15 | Compound10 | All 45 |
|---|---:|---:|---:|---:|
| Four-example TO | 58.04 | 81.15 | 54.06 | 64.86 |
| Direct, identity reference | 61.24 | 82.72 | 56.75 | 67.40 |
| Direct, clean mean reference | 62.38 | 82.84 | 57.20 | 68.05 |
| Retrieved paths, sparse endpoints | 62.43 | 82.41 | 74.31 | 71.73 |
| Confidence rule, cosine endpoints | 63.18 | 82.84 | 74.51 | 72.25 |
| Confidence rule, sparse endpoints | 63.09 | 82.84 | 74.95 | 72.31 |

The primary rule improved over the direct baseline by 17.12 points [1.65, 36.02] on compounds. Across all tasks the corresponding interval included zero at +3.68 points [−0.19, 8.75]. The confidence rule changed the mean on six tasks relative to direct steering, with five gains and one loss. The other 39 means were unchanged. The biggest improvements came from returning the first letter of a capital city and the first letter of an antonym. Removing the largest gain leaves a positive mean difference of 2.49 points over direct steering.

The confidence rule requested search in 121 of 270 task and draw combinations. It used two calls for 23, one retrieved operator for one, and the direct update for 246. Search would score 62.77 paths per draw on average including skipped draws, compared with 138.90 under the primary rule. We did not measure wall-clock savings. On the three draws with a verified prompting comparison, the confidence rule averaged 72.44% and four-shot prompting averaged 69.34%, a difference of 3.10 points [−1.53, 8.93].

### What the sparse code contributes

On the original compounds, the shortlist contained both annotated constituents in **46 of 60** draws compared with **14 of 60** for the same number of cosine neighbors. With both positions restricted to this shortlist, accuracy was 66.74% versus 57.70%, a difference of 9.04 points [−0.50, 26.00]. Allowing all sources at the first step reduced the accuracy gap to 0.07 points. Under the confidence rule, the all-task difference between sparse and cosine retrieval was 0.06 points [−0.11, 0.29]. The evidence is stronger for finding annotated constituents than for a final accuracy advantage over cosine retrieval.

Forcing the annotated skill pair in the original order achieved 79.44% versus 17.75% in reverse. All ten task means were higher in the original order. The corresponding results for the twelve additional pairs were 67.17% and 6.17%. This controlled [order comparison](chain_order.csv) supplies both identities and uses two calls on each side.

On the [additional pairings](chain_extra.csv), the primary rule reached **55.33%** compared with 35.56% for direct steering, 31.28% for TO and 40.44% for four-shot prompting. The difference from direct steering was 19.78 points [5.44, 36.33]. This set includes new ordered pairs on existing inputs, so its scores are kept separate.

See the [paired summary](chain_summary.json), [first three draws](chain_test.csv) and [second three draws](chain_fresh.csv). The guarded estimates above replay logged decisions. A [standalone check](chain_confirm.py) on seed 81 runs the confidence rule directly, without the other retrieval controls in the batch.

### Standalone check

With the rule and implementation fixed, [one further draw](chain_confirm.csv) used seed 81 across the same 45 tasks and 2,216 queries. It reran extraction and selection from the new demonstrations. Each method generated separately. The deployed policy scored **71.35%**, compared with 64.85% for TO, 67.71% for the clean direct update and 69.53% for four-shot prompting. It searched on 22 tasks and used two calls on four. The paired difference from TO was +6.50 points [1.74, 12.26]. The differences from direct steering and prompting were +3.64 [−0.04, 8.89] and +1.82 [−2.52, 7.51]. This checks robustness to the demonstrations and batching on familiar tasks. The six-draw summary excludes seed 81.

## Why use ordered execution?

Adding an estimate of the selected skills to the target operator was unhelpful in a [development screen](skill_dev_summary.json). Of 15 corrections across five families, the best two matched the adaptive baseline at 89.24%. Transferring preferences over the 12 schedules from held-out historical examples also failed to improve that baseline. This screen used the earlier library and only the 12 development tasks at seeds 10 and 11.

For a task such as returning the first letter of the country containing a landmark, an intermediate country name lets us check the two operations separately. The first model call generates a short answer. The next call takes the first line of that answer as its input. Both use frozen attention operators. There are no hand-coded transformations in the inference path.

## Data separation

[clean_bank.py](clean_bank.py) removes every case-folded evaluation and few-shot input from all source pools before mining. Compound tasks had originally been split separately from their base tasks. The [counts](clean_counts.json) give the original and retained pool sizes, including rows that might never have been sampled. The exclusion step uses input strings only. The composition experiments share the resulting library across all retrieval controls.

For each of 32 sources, 48 contexts yield three-example and ten-example operators. The 3-example contexts also supply residual contrasts at layers 12 and 16. For a leave-one-task-out target, we remove the corresponding entry before computing the common direction, sparse code, mean reference and candidate list. The 10-example operators come from historical sources. Every target still supplies four examples.

## Decision rule

1. Use [four held-out folds](adaptive.md) to choose a role schedule. Each fold rebuilds the operator using the other three examples. This gives the direct baseline and its mean token loss.
2. Estimate a sparse code on all four examples. Use its support as the list of possible final operations. For each such operation, also consider preceding it with any other eligible library operator. A library of size N and a shortlist of size m yield at most mN paths, including the single-operation candidates. First-stage results are shared across candidate paths. Reject paths producing a blank intermediate on a demonstration.
3. Score each candidate on the four examples. A hit requires the greedy token at every gold answer position to match. The rule compares the mean of four length-normalized losses and requires at least three hits. A path must improve strictly over the direct baseline. The examples select the path, so these scores are adaptation criteria. Only disjoint queries determine reported accuracy.
4. Freeze one decision before reading the evaluation inputs. A direct answer or a retrieved single operation takes one model call per query. An ordered pair takes two. A blank first line at serving time passes the input through to the second call. Each call has the same eight-token generation cap. The number of calls excludes the one-time search.

The [study plan](chain_plan.json) fixes the primary comparison and 12 additional pairings. The main table uses the 45 original targets with six draws of demonstrations. The first three draws use seeds 20–22 and the other three use 61–63. The tasks and evaluation inputs are shared across draws. The additional study uses seeds 71–73 and reuses the evaluation inputs of 12 source tasks with newly composed answers. These tasks share components with the original study and are reported separately. On the first three original draws, the four-shot prompting control is rescored from the archived extension run after matching all demonstrations and queries. On the additional pairs, the same prompt format is evaluated directly. The label construction functions are isolated in [chain_extra.py](chain_extra.py).

## Controls and uncertainty

- **Adaptive** uses the clean library mean. **No dictionary** separately calibrates the same 12 schedules against the identity. **TO** uses the four-example adaptation with generated answer tokens. All three use the same examples and queries as the chain.
- **Cosine** uses as many highest-scoring anchors as there are sparse endpoints. **Random** draws the same number of endpoints outside the sparse support. Some of these can be valid alternatives. Both retain the full first-stage search. The controls share identical path evaluations where their candidates overlap.
- **Narrow** requires both operations to be in the support. **Single** permits only a retrieved single operation or the direct baseline. **Loss** removes the three-hit requirement.
- The secondary [confidence rule](confidence.py) was added after observing early first-split switches on geography tasks. It skips search when at least three of four direct held-out losses fall below log(2), a geometric mean token probability above one half. The offline analysis replays this decision from logged losses and predictions. Savings refer to skipped searches, without a wall-clock claim.
- The [order diagnostic](chain_order.py) supplies the two known constituent identities and compares their annotated order against the reverse. Neither the identities nor this diagnostic inform selection. This control uses the same two calls per query in both directions.
- Scores use the repository's leading-word match, case-sensitive for the composite tasks. We also score complete normalized first lines. We average draws within each task before drawing 50,000 paired bootstrap samples of tasks. Intervals describe the observed task collection. They do not account for prior exploration on these benchmarks or shared underlying mappings.

## Running the study

Follow the [GPU setup](../../README.md#run-the-experiments), including Task Operator. Run these commands from this directory. A clean checkout generates the target operators and prompting control during the run.

```sh
python clean_bank.py
python ordered.py dev test fresh
python clean_codes.py dev test fresh
python chain_run.py dev test fresh
python chain_extra.py
python chain_order.py --run
python chain_order.py
python chain_confirm.py --run
python chain_confirm.py
python chain_report.py --verify .
python test_chain.py
```

To read only the saved score tables, run `python chain_report.py`. The raw ledgers are local artifacts. A [hash record](chain_receipt.json) identifies the runs used for verification. Verification rebuilds the expected pools, checks every query, shortlist and routing decision, and recalculates both metrics from text. The development screen uses `skill_dev.py` followed by `skill_dev_report.py`.

For a new task run `python chain_steer.py job.json --guard`. See the [example job](chain_example.json). The JSON object contains `examples`, a list of four input-answer pairs, and `inputs`, a list of query strings. Use `--exclude` if testing an existing library entry. The optional `--guard` skips confident tasks and `--narrow` limits both stages to the support. The single-task utility runs only the requested candidates. BF16 batch shapes can affect close decisions and generations compared with the joint evaluation.
