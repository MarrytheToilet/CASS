"""Serving-cost accounting for the k-curve (Llama-3.1-8B tokenizer, CPU only).

Per query: ICL-k prompt tokens vs the zero-shot prompt used by every steering row.
One-time per task: tokens processed to extract the CASS-v2 signature
(k*6 positive + k*6 corrupted reorderings + k zero-shot demo queries) plus the
single extra forward over the 2 injection-layer states (negligible).
"""
import json
import random
import numpy as np
from transformers import AutoTokenizer
from v2lib import NEW, SUITES, SEEDS, get_task, demos, zs_prompt, icl_prompt, build_fewshot_pair_prompts
from cass.config import MODEL_PATHS


def main():
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATHS['llama31-8b']))
    n = lambda s: len(tok(s, add_special_tokens=True)['input_ids'])
    rows = {}
    for k in [1, 2, 4, 8, 10]:
        per_query, zero, extract = [], [], []
        for suite, names in SUITES:
            for name in names:
                task = get_task(name)
                qs = task.eval_queries[:20]
                for seed in SEEDS:
                    ex = demos(task, seed, k)
                    per_query.append(np.mean([n(icl_prompt(ex, x)) for x, y in qs]))
                    zero.append(np.mean([n(zs_prompt(x)) for x, y in qs]))
                    pp, pc = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
                    extract.append(sum(n(p) for p in pp + pc) + sum(n(zs_prompt(x)) for x, y in ex))
        rows[k] = dict(icl_prompt_tokens=float(np.mean(per_query)), zero_shot_prompt_tokens=float(np.mean(zero)),
                       extra_tokens_per_query_icl=float(np.mean(per_query) - np.mean(zero)),
                       cass_one_time_extraction_tokens=float(np.mean(extract)),
                       break_even_queries=float(np.mean(extract) / (np.mean(per_query) - np.mean(zero))))
        print(k, rows[k], flush=True)
    (NEW / 'token_costs.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
