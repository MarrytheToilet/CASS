"""Mine paired three- and ten-example attention operators on library data only."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "2026-12-baselines"
sys.path.insert(0, str(BASE))
from transfer_to import core, CFG, get_task, HookedLM  # noqa: E402
from v2lib import ALL_TASKS  # noqa: E402

B = HERE / "bank"
SAMPLES = 12


def mining_sets(name):
    """Same query and three most recent examples in each paired measurement."""
    task = get_task(name)
    rng = np.random.default_rng(20261224 + ALL_TASKS.index(name))
    pool = task.dict_pool
    order = rng.permutation(len(pool))
    reserved = [pool[i] for i in order[:16]]
    banned = {x for x, y in reserved}
    candidates = [pool[i] for i in order[16:] if pool[i][0] not in banned]
    examples = []
    for _ in range(SAMPLES):
        idx = rng.choice(len(candidates), 11, replace=False)
        cases = [candidates[j] for j in idx]
        assert len({x for x, y in cases}) == 11
        examples.append((cases[:-1], cases[-1]))
    return examples, reserved


def tensorize(circuit):
    """[layer, slot, head, 1+d_head], with content and output last."""
    layers = []
    meta = circuit["meta"]
    for i in range(meta["n_layers"]):
        records = circuit["records_by_layer"][i]
        assert [r["position_type"] for r in records] == (
            ["template"] * len(meta["n_template_ranks"]) + ["content", "output"]
        )
        assert meta["n_template_ranks"] == list(range(len(records) - 2))
        w = torch.stack([r["w"] for r in records], dim=0)
        b = torch.stack([r["context_heads"] for r in records], dim=0)
        layers.append(torch.cat((w[..., None], b), dim=-1))
    return torch.stack(layers).float()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="llama31-8b")
    args = p.parse_args()
    torch.set_num_threads(2)
    dest = B / args.model
    dest.mkdir(parents=True, exist_ok=True)
    lm = HookedLM(args.model)
    lm.model.set_attn_implementation("eager")
    start = time.monotonic()
    for i, name in enumerate(ALL_TASKS):
        path = dest / (name + ".pt")
        if path.exists():
            continue
        examples, _ = mining_sets(name)
        data = {}
        for k in (3, 10):
            raw = []
            for ctx, (x, y) in examples:
                ds = [dict(input=a, output=b) for a, b in ctx[-k:]]
                sample = core._extract_one_sample(
                    lm.model, lm.tok, ds, dict(input=x), " " + y, CFG, keep_on_device=True
                )
                assert sample is not None
                raw.append(sample)
            t = tensorize(core._aggregate_circuits(raw, CFG))
            assert torch.isfinite(t).all()
            data[k] = t.cpu()
        assert data[3].shape == data[10].shape
        torch.save(data, path.with_suffix(".partial.pt"))
        path.with_suffix(".partial.pt").replace(path)
        print(i + 1, name, list(data[3].shape), round(time.monotonic() - start, 2))
    print("DONE")


if __name__ == "__main__":
    main()
