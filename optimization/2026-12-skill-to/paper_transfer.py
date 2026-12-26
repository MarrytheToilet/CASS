"""Run the same three paired target draws on a different backbone."""

import sys
import time
import torch
import json
from bank import HERE, ALL_TASKS, HookedLM, tensorize
import clean_bank
import clean_codes
import chain_steer
from transfer_to import demos, generate, icl_prompt, SUITES, DEV_TASKS, get_task, extract, accuracy
from replay import predict, canonical
from task_operator.tokenization import encode_prompt_ids


def load(model):
    lm = HookedLM(model)
    tok = lm.tok
    if tok.bos_token_id is None or tok.encode("Q: test")[0] != tok.bos_token_id:
        from tokenizers.processors import TemplateProcessing

        if tok.bos_token_id is None:
            tok.bos_token = tok.eos_token
        tok.backend_tokenizer.post_processor = TemplateProcessing(
            single="$SINK $A".replace("$SINK", tok.bos_token),
            special_tokens=[(tok.bos_token, tok.bos_token_id)],
        )
    sample = "Q: Rome\nA:"
    assert tok.encode(sample) == encode_prompt_ids(tok, sample, attention_sink=True)[0].tolist()
    return lm


@torch.no_grad()
def main(model, seeds):
    torch.set_num_threads(2)
    start = time.monotonic()
    folder = HERE / ("bank_" + model)
    clean_bank.CLEAN = clean_codes.CLEAN = chain_steer.CLEAN = folder
    clean_bank.MODEL = model
    clean_bank.HookedLM = load
    clean_bank.main()
    lm = load(model)
    last = "-"
    dest = HERE / f"paper_{model}.jsonl"
    done = set()
    if dest.exists():
        done = {(r["task"], r["seed"]) for r in map(json.loads, dest.read_text().splitlines())}
    with dest.open("a") as fp:
        for suite, names in SUITES:
            for name in names:
                if name in DEV_TASKS or all((name, s) in done for s in seeds):
                    continue
                omit = name if name in ALL_TASKS else None
                if last != omit:
                    runner = chain_steer.SkillChain(lm, exclude=omit)
                    last = omit
                assert name not in runner.ops
                task = get_task(name)
                qs = task.eval_queries
                bare = [(x, "") for x, y in qs]
                for seed in seeds:
                    if (name, seed) in done:
                        continue
                    ex = demos(task, seed, 4)
                    decision = runner.fit(ex, seed, guard=True)
                    lm.model.set_attn_implementation("eager")
                    try:
                        circuit, pseudo, count = extract(lm, ex)
                        op = canonical(tensorize(circuit)).to(lm.device)
                    finally:
                        lm.model.set_attn_implementation("sdpa")
                    pred = predict(lm, {"to": op, "adaptive": runner.direct}, bare)
                    pred["chain"] = (
                        pred["adaptive"]
                        if runner.path == "adaptive"
                        else runner.generate([x for x, y in qs])
                    )
                    pred["icl4"] = generate(lm, [icl_prompt(ex, x) for x, y in qs])
                    acc = {
                        k: accuracy(ps, [y for x, y in qs], case_sensitive=suite == "compound")
                        for k, ps in pred.items()
                    }
                    row = dict(
                        model=model,
                        task=name,
                        suite=suite,
                        seed=seed,
                        examples=ex,
                        queries=qs,
                        decision=decision,
                        pseudo=pseudo,
                        count=count,
                        predictions=pred,
                        acc=acc,
                    )
                    fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    fp.flush()
                    done.add((name, seed))
                    print(
                        model,
                        len(done),
                        name,
                        seed,
                        runner.path,
                        round(time.monotonic() - start, 1),
                    )
    assert len(done) >= 45 * len(seeds)
    print("ALL_FINISHED")


if __name__ == "__main__":
    main(sys.argv[1], list(map(int, sys.argv[2:])))
