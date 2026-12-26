"""One idle GPU. Synchronized latency at equal query batch size, plus full input accounting."""

import json
import time
import statistics
import torch
from bank import HERE, HookedLM, tensorize
from chain_steer import SkillChain
from transfer_to import extract, icl_prompt, zs_prompt, generate
from replay import MODEL, canonical, predict
from chain import middle
from clean_codes import load_bank


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def bench(fn, reps=5):
    result = fn()
    times = []
    for _ in range(reps):
        t = clock()
        result = fn()
        times.append((clock() - t) * 1000)
    return result, dict(ms=times, median=statistics.median(times))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    bank = load_bank(lm.device)[10]
    cases = [
        r
        for f in ("chain_confirm", "paper_82", "paper_83")
        for r in map(json.loads, (HERE / (f + ".jsonl")).read_text().splitlines())
    ]
    assert len(cases) == 135
    summary = dict(device=torch.cuda.get_device_name(), batch=16, latency={}, tokens=[])
    runner = SkillChain(lm)
    for name in ["english-italian", "country-capital+lowercase-first-letter"]:
        r = next(r for r in cases if r["task"] == name and r["seed"] == 81)
        ex = r["examples"]
        inputs = [x for x, y in r["queries"][:16]]
        qs = [(x, "") for x in inputs]
        assert len(qs) == 16

        def upstream():
            lm.model.set_attn_implementation("eager")
            try:
                return canonical(tensorize(extract(lm, ex)[0])).to(lm.device)
            finally:
                lm.model.set_attn_implementation("sdpa")

        to, t0 = bench(upstream, 3)
        decision, t1 = bench(lambda: runner.fit(ex, 81, guard=True), 3)
        assert decision["selected"] == r["decision"]["selected"]
        print(name, decision["selected"], t1["median"])

        def prompt():
            return generate(lm, [icl_prompt(ex, x) for x in inputs], batch_size=16)

        _, tc = bench(lambda: runner.generate(inputs))
        _, ta = bench(lambda: predict(lm, {"direct": runner.direct}, qs))
        _, tt = bench(lambda: predict(lm, {"to": to}, qs))
        _, ti = bench(prompt)
        summary["latency"][name] = dict(
            path=runner.path, setup=t1, setup_to=t0, chain=tc, direct=ta, to=tt, icl4=ti
        )
    for r in cases:
        inputs = [(x, "") for x, _ in r["queries"]]
        path = r["decision"]["selected"]
        bare = [len(lm.tok.encode(zs_prompt(x))) for x, _ in inputs]
        four = [len(lm.tok.encode(icl_prompt(r["examples"], x))) for x, _ in inputs]
        if "|" in path:
            op = bank[path.split("|")[0]]
            mid = predict(lm, {"a": op}, inputs)["a"]
            second = [len(lm.tok.encode(zs_prompt(x))) for x, _ in middle(mid, inputs)]
        else:
            second = [0] * len(bare)
        summary["tokens"].append(
            [r["task"], r["seed"], len(bare), sum(bare), sum(second), sum(four)]
        )
    (HERE / "paper_cost.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
