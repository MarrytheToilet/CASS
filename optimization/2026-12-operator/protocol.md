# Reference and strength study

This follow-up was designed after the first round of transfer results. The existing paper operator and all preceding comparisons remain intact. The goal is to improve four-example steering without extra model passes at extraction or serving time. The input data are the 24 prompted states and four bare states already used for the signature.

Compare the following on the 12 original development tasks with demonstration seeds 10, 11, 12. Match the same query sets, layer pairs, gain, norm scaling, support, greedy decoder, and prompt format as the calibrated comparison. Llama uses layers 12/16 and c=1, Qwen2.5 uses 15/21 and c=0.25, Mistral uses 10/16 and c=0.25. A block number denotes the output of that block, starting at one.

* z_only and cass are the unmodified matched controls.
* protect removes the component of the correction along the projected demonstration step. The step length in its own direction is preserved exactly.
* recenter subtracts the source skill contrast from its clean mean and inserts the target demonstration direction at the matched norm.
* target substitutes the average of the 24 prompted target states for the source clean mean. It retains the selected projection and gate.
* target_full uses the target mean and the unscaled alignment gate on all models.
* mix interpolates source and target reference states using the alignment as the source weight.
* adaptive projects the discrepancy between the four observed contextual states and the stepped bare states onto the proposed correction. The ratio of inner products, clipped to [0,1], gives a per-layer coefficient. It replaces the scaled gate. The deeper layer uses cached bare states as a proxy.

Choose one new rule with positive average development gain and no model losing more than one point. Rank by mean difference from cass across all three models with equal weights. If none qualifies, evaluate the highest-mean candidate as exploratory. Resolve exact ties by the order above. Do not select a different rule for each model. The two target variants coincide for Llama and share predictions there.

Run the selected rule, current CASS and z-only with fresh demonstration seeds 41, 42, 43 on all 45 non-development tasks, keeping the same queries. Prior work has inspected those tasks. This is a test of new draws on existing tasks. The main comparison is against CASS, paired by task after averaging draws, with all 45 targets weighted equally. Report all three models, task suites and paired bootstrap intervals. Keep experimental changes separate from the paper and baseline software until inspected.

## Additional rank-one control

During the development runs, before any seeds 41–43 were evaluated, we added a separate check of the missing shared coordinate. After applying the single selected rule, overwrite only the component along the original shared direction with the corresponding coordinate of the mean prompted state. Sparse retrieval still excludes that direction. This is an extra intervention, reported separately from the primary comparison, with no further optimization or retuning. Both variants use the same demonstrations and the same number of model calls.
