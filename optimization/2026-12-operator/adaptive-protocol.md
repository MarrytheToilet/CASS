# Per-task calibration of the existing operator

Added after the recentered reference and shared-coordinate intervention had completed their LOTO20 comparisons. This new evaluation changes to demonstration seeds 51, 52 and 53 on the same 45 targets, with no changes after looking at these draws. All three checkpoints use their previous layer pairs and calibrated alignment multipliers.

For each target rebuild the signatures four times, excluding one pair entirely in each fold. The three remaining prompts each use both orders of the other two examples. Score the omitted answer by mean log probability per token, averaging the four omitted examples equally. Intervene only at the final prompt position in a causal teacher-forced pass. Include the space before the answer, with no newline or EOS target. For ties prefer gain 1.5, then 1, then 2, with the old reference and no restoration first at equal gain. Keep this decision fixed for all queries.

* Primary comparison: select among the original and recentered references, each with and without restoration of the shared coordinate and gain in {1.5,1,2}. Compare the selected configuration with the original alignment-gated CASS at gain 1.5, without restoration.
* Matched selection control: independently optimize the same three gains and the restoration flag with the projection disabled. Also record the plain z-only control at gain 1.5.
* Replicate the fixed recentered reference with shared-coordinate restoration at gain 1.5. This is a secondary comparison.
* Charge the 24 extra fold inputs and all candidate prompt/answer prefixes, distinguishing the 12 CASS candidates from the 6 control candidates. Test queries still contain no demonstrations.
* Report all three models. Average the three seeds before computing paired task intervals. A mean over these three fixed models uses the same resampled tasks for every model. The experiment does not use the labels of any serving queries for operator selection.

## Separate attribution check

After seeing the 41–43 aggregate for the shared-coordinate variant, and while the adaptive runs were executing, we added two matched controls at gain 1.5 on all 51–53 draws. Restore the shared coordinate after (i) the unmodified CASS projected update or (ii) z-only. These comparisons are secondary. They isolate the shared coordinate, the effect of changing the reference at fixed restoration, and the contribution of the projected correction when both arms restore the same coordinate. No choices in the automatic method are changed.
