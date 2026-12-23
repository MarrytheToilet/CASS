"""Prompt accounting for the optional calibration on the 45 tasks, seeds 51-53."""

from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from operator_study import DEV_TASKS, SUITES, get_task, demos, zs_prompt, build_fewshot_pair_prompts
from cass.config import MODEL_PATHS
from cass.tasks import icl_prompt
from cass.self_calibration import fold_inputs, _answer_ids, candidates

HERE = Path(__file__).resolve().parent


def run():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATHS["llama31-8b"], local_files_only=True)

    def count(prompts):
        return sum(map(len, tokenizer(prompts)["input_ids"]))

    rows = []
    for suite, names in SUITES:
        for name in names:
            if name in DEV_TASKS:
                continue
            task = get_task(name)
            qs = task.eval_queries[:20]
            for seed in [51, 52, 53]:
                ex = demos(task, seed, 4)
                pos, _ = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
                extract = count(pos) + count([zs_prompt(x) for x, y in ex])
                fold = count(fold_inputs(ex))
                prefix = sum(sum(map(len, _answer_ids(tokenizer, x, y))) - 1 for x, y in ex)
                bare = count([zs_prompt(x) for x, y in qs]) / len(qs)
                icl = count([icl_prompt(ex, x) for x, y in qs]) / len(qs)
                rows.append(
                    dict(
                        task=name,
                        seed=seed,
                        extract=extract,
                        fold=fold,
                        prefix=prefix,
                        bare=bare,
                        icl=icl,
                    )
                )
    d = pd.DataFrame(rows)
    assert len(d) == 135
    path = HERE / "llama31-8b-auto.csv"
    if path.exists():
        cols = ["extract", "fold", "prefix"]
        measured = pd.read_csv(path)
        key = ["task", "seed"]
        assert np.array_equal(
            d.sort_values(key)[cols].to_numpy(), measured.sort_values(key)[cols].to_numpy()
        )
    a = d.mean(numeric_only=True).to_dict()
    a.pop("seed")
    a["auto_setup"] = a["extract"] + a["fold"] + len(candidates()) * a["prefix"]
    a["fixed_break_even"] = a["extract"] / (a["icl"] - a["bare"])
    a["auto_break_even"] = a["auto_setup"] / (a["icl"] - a["bare"])
    (HERE / "calibration_costs.json").write_text(json.dumps(a, indent=2) + "\n")
    print(a)


if __name__ == "__main__":
    run()
