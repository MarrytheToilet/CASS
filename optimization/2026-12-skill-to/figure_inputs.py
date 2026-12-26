"""Export the clean dictionary geometry and a recorded example for the editable diagram."""

import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets" / "cass-overview"


def one(name):
    with (HERE / (name + ".jsonl")).open() as fp:
        return next(
            r
            for r in map(json.loads, fp)
            if r["task"] == "country-capital+lowercase-first-letter" and r["seed"] == 20
        )


def main():
    data = json.loads((HERE / "paper_geometry.json").read_text())
    with (ASSETS / "anchor-cosines.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            "task_id_a,task_a,family_a,task_id_b,task_b,family_b,cosine_raw,cosine_after_removal".split(
                ","
            )
        )
        w.writerows(data["pairs"])
    a = one("clean_codes_test")
    b = one("chain_test")
    assert a["examples"] == b["examples"]
    j = [x for x, y in b["queries"]].index("Armenia")
    chosen = b["choices"]["skill/wide"]
    assert chosen == "country-capital|lowercase-first-letter"
    paths = {
        k: b["scores"][k]
        for k in (
            "country-currency|lowercase-first-letter",
            "lowercase-first-letter|country-capital",
            chosen,
        )
    }
    predictions = {
        k: b["predictions"][k][j].strip().splitlines()[0]
        for k in ["country-capital", chosen, "adaptive"]
    }
    out = dict(
        task=a["task"],
        seed=a["seed"],
        examples=a["examples"],
        weights=a["weights"],
        paths=paths,
        predictions=predictions,
        query="Armenia",
        folds=a["loss"]["mean/" + a["mode"]],
        mode=a["mode"],
        loss=mean(a["loss"]["mean/" + a["mode"]]),
    )
    (ASSETS / "compound-case.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
