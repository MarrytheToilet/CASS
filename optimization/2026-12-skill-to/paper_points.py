"""Build the published t-SNE coordinates and audited support shares from local traces."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent


def main():
    raw = np.load(HERE / "trace_map.npz")
    xy = TSNE(
        perplexity=80, early_exaggeration=6, init="pca", random_state=4
    ).fit_transform(raw["components"])
    np.savez_compressed(
        HERE / "paper_map.npz",
        **{k: raw[k] for k in raw.files if k != "components"},
        map=xy[:1536],
        map_sig=xy[1536:],
    )
    rows = []
    for split in ("test", "fresh"):
        scores = pd.read_csv(HERE / f"chain_{split}.csv").set_index(["task", "seed"])
        for line in (HERE / f"clean_codes_{split}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["suite"] != "compound":
                continue
            t, s = r["task"], r["seed"]
            a, b = t.split("+")
            w = r["weights"]
            assert np.isclose(sum(w.values()), 1)
            assert set(w) == set(scores.loc[(t, s), "endpoints_skill"].split("|"))
            rows.append(
                dict(
                    task=t,
                    seed=s,
                    base=w.get(a, 0),
                    modifier=w.get(b, 0),
                    other=sum(x for k, x in w.items() if k not in (a, b)),
                    acc=scores.loc[(t, s), "guard_skill"],
                )
            )
    df = pd.DataFrame(rows)
    assert len(rows) == 60 and not df.duplicated(["task", "seed"]).any()
    df.to_csv(HERE / "paper_recipes.csv", index=False)


if __name__ == "__main__":
    main()
