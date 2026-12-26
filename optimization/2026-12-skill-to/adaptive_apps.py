"""Independent application transfer of the frozen all-configuration selector."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from application_check import tasks, metric, HERE, ID, APPS

ARMS = ["to", "previous", "ordered", "adaptive", "nodict"]
STAMP = hashlib.sha256((HERE / "adaptive_plan.json").read_bytes()).hexdigest()


def run():
    import torch
    from steer import fit, get_mean
    from bank import HookedLM, tensorize
    from replay import predict, MODEL, canonical
    from correction import contrast
    from position import rebuild

    lm = HookedLM(MODEL)
    torch.set_num_threads(2)
    start = time.monotonic()
    assert json.loads((HERE / "adaptive_plan.json").read_text())["adaptive"] == "task/all"
    ref = get_mean(lm.device)
    path = HERE / "adaptive_apps.jsonl"
    refs = {
        (r["task"], r["seed"]): r
        for r in map(json.loads, (HERE / "applications.jsonl").read_text().splitlines())
    }
    done = set()
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            assert r["plan"] == STAMP
            done.add((r["task"], r["seed"]))
    with torch.no_grad(), path.open("a") as fp:
        for name, suite, seed, ex, qs in tasks():
            if (name, seed) in done:
                continue
            row = refs[name, seed]
            assert row["examples"] == [list(p) for p in ex] and row["valid"] == 4
            circuit = rebuild(lm, dict(examples=ex, pseudo=row["pseudo"], used=4))
            to = canonical(tensorize(circuit)).to(lm.device)
            state = fit(lm, ex, ref)
            ops = {
                "to": to,
                "previous": contrast(to, ref),
                "ordered": state["ordered"],
                "adaptive": state["task"],
                "nodict": state["nodict"],
            }
            preds = {k: [] for k in ARMS}
            # Limit the peak KV allocation in a long-prompt batch.
            size = max(len(lm.tok.encode(x)) for x, y in qs)
            chunk = min(50, max(5, 1800 // (size + 12)))
            for j in range(0, len(qs), chunk):
                batch = predict(lm, ops, qs[j : j + chunk])
                for k in ARMS:
                    preds[k].extend(batch[k])
            r = dict(
                task=name,
                suite=suite,
                seed=seed,
                plan=STAMP,
                queries=qs,
                examples=ex,
                predictions=preds,
                acc={k: metric(name, suite, v, qs) for k, v in preds.items()},
                choice=state["choice"],
                simple_choice=state["simple_choice"],
                loss=state["loss"],
            )
            fp.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add((name, seed))
            print(len(done), name, seed, r["choice"], round(time.monotonic() - start, 1))
    assert len(done) == 36
    print("DONE")


def check(folder):
    from adaptive import choose
    import pandas as pd

    pairs = {(n, g, s): (ex, qs) for n, g, s, ex, qs in tasks()}
    out = []
    for r in map(json.loads, (folder / "adaptive_apps.jsonl").read_text().splitlines()):
        name, suite, seed = key = tuple(r[c] for c in ID)
        ex, qs = pairs.pop(key)
        assert r["examples"] == [list(z) for z in ex] and r["queries"] == [list(z) for z in qs]
        assert r["plan"] == STAMP and list(r["predictions"]) == ARMS
        assert r["choice"] == choose(r["loss"], "mean", "all")
        assert r["simple_choice"] == choose(r["loss"], "simple", "all")
        for k, p in r["predictions"].items():
            assert r["acc"][k] == metric(name, suite, p, qs)
        out.append(
            dict(
                task=name,
                suite=suite,
                seed=seed,
                n=len(qs),
                choice=r["choice"],
                simple_choice=r["simple_choice"],
                **r["acc"],
            )
        )
    assert not pairs
    return pd.DataFrame(out).sort_values(ID).reset_index(drop=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "adaptive_apps.csv")
    args = cli.parse_args()
    if args.run:
        run()
        return
    import pandas as pd

    if args.verify:
        df = check(args.verify)
        if args.output.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(args.output), df, check_exact=False, rtol=1e-12, atol=1e-12
            )
        else:
            df.to_csv(args.output, index=False, mode="x")
    df = pd.read_csv(args.output).set_index(ID, verify_integrity=True).sort_index()
    assert df.index.equals(pd.read_csv(APPS / "applications.csv").set_index(ID).sort_index().index)
    assert df.n.sum() == 2700
    d = df[ARMS].groupby(level=["suite", "task"]).mean()
    print(d.round(5).to_string())
    print(d.groupby(level="suite").mean().round(5).to_string())


if __name__ == "__main__":
    main()
