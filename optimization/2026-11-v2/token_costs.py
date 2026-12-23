"""Count unpadded input tokens for the deployed context contrast and optional checks.

The ablation cache also stores shuffled-label contrasts and replacement states.
Neither is used in the deployed signature. The routing totals weight each task
and draw equally and charge setup even when a task ultimately uses prompting.
"""

import csv
import json
import random
import sys

import numpy as np
from transformers import AutoTokenizer
from v2lib import NEW, SUITES, SEEDS, get_task, demos, zs_prompt, icl_prompt, build_fewshot_pair_prompts
from cass.config import MODEL_PATHS

sys.path.insert(0, str(NEW.parent / "2026-12-cycle2"))
from strict_check import fold_prompts


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATHS["llama31-8b"]), local_files_only=True)

    def count(prompts):
        return sum(map(len, tok(prompts, add_special_tokens=True)["input_ids"]))

    with (NEW.parent / "2026-11-round4" / "scores.csv").open() as file:
        routing = {
            (r["task"], int(r["seed"])): float(r["check_icl3"]) > float(r["check_cass"])
            for r in csv.DictReader(file)
        }
    with (NEW.parent / "2026-12-cycle2" / "strict.csv").open() as file:
        rebuild = {
            (r["task"], int(r["seed"])): float(r["icl3"]) > float(r["strict"])
            for r in csv.DictReader(file)
        }
    assert routing.keys() == rebuild.keys()
    rows = {}
    for k in [1, 2, 4, 8, 10]:
        costs = []
        for suite, names in SUITES:
            for name in names:
                task = get_task(name)
                qs = task.eval_queries[:20]
                for seed in SEEDS:
                    ex = demos(task, seed, k)
                    p = count([icl_prompt(ex, x) for x, _ in qs]) / len(qs)
                    bare = count([zs_prompt(x) for x, _ in qs]) / len(qs)
                    pos, _ = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
                    extract = count(pos) + count([zs_prompt(x) for x, _ in ex])
                    check = strict_extra = 0
                    if k == 4:
                        strict, icl3, zs = fold_prompts(ex)
                        check, strict_extra = count(icl3 + zs), count(strict)
                    costs.append(
                        (
                            p,
                            bare,
                            extract,
                            check,
                            strict_extra,
                            suite == "loto",
                            routing[name, seed],
                            rebuild[name, seed],
                        )
                    )
        a = np.array(costs)
        assert a.shape == (171, 8)
        p, bare, extract, check, extra = a.mean(axis=0)[:5]
        diff = p - bare
        row = dict(
            icl_prompt_tokens=p,
            zero_shot_prompt_tokens=bare,
            extra_tokens_per_query_icl=diff,
            cass_one_time_extraction_tokens=extract,
            break_even_queries=extract / diff,
        )
        if k == 4:
            loto = a[a[:, 5] == 1]
            saved = ((loto[:, 0] - loto[:, 1]) * (1 - loto[:, 6])).mean()
            strict_saved = ((loto[:, 0] - loto[:, 1]) * (1 - loto[:, 7])).mean()
            strict_setup = loto[:, 2:5].sum(axis=1).mean()
            row.update(
                cached_check_tokens=check,
                strict_additional_tokens=extra,
                with_cached_check=(extract + check) / diff,
                with_strict_check=(extract + check + extra) / diff,
                loto32_routed_setup=(loto[:, 2] + loto[:, 3]).mean(),
                loto32_routed_saving=saved,
                loto32_routed_break_even=(loto[:, 2] + loto[:, 3]).mean() / saved,
                loto32_strict_setup=strict_setup,
                loto32_strict_saving=strict_saved,
                loto32_strict_break_even=strict_setup / strict_saved,
            )
        rows[k] = row
        print(k, row, flush=True)
    (NEW / "token_costs.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
