"""Verify the preliminary development-only intervention and profile probes."""

import json
import numpy as np
from report import HERE, read
from cass.evaluate import accuracy


def normalized(values):
    values = np.array(values)
    return (values - values.mean()) / (values.std() + 1e-8)


def main():
    profiles = json.loads((HERE / "skill_profiles.json").read_text())
    keys = list(next(iter(profiles.values())))
    assert len(profiles) == 32 and all(list(p) == keys for p in profiles.values())
    profiles = {k: normalized(list(d.values())) for k, d in profiles.items()}
    rows = []
    for r, baseline in zip(
        read(HERE / "skill_dev.jsonl"), read(HERE / "adaptive_dev.jsonl"), strict=True
    ):
        assert all(r[k] == baseline[k] for k in ("task", "suite", "seed", "queries", "examples"))
        assert r["weights"] == baseline["support"] and r["task"] not in r["weights"]
        for k, preds in r["predictions"].items():
            assert (
                accuracy(
                    preds, [y for x, y in r["queries"]], case_sensitive=r["suite"] == "compound"
                )
                == r["acc"][k]
            )
        results = dict(r["acc"])
        risk = normalized([np.mean(baseline["loss"]["mean/" + k]) for k in keys])
        prior = sum(w * profiles[n] for n, w in r["weights"].items())
        assert keys[int(risk.argmin())] == baseline["decisions"]["task/all"]
        assert results[keys[int(risk.argmin())]] == results["adaptive"]
        for w in (0.1, 0.25, 0.5, 1.0):
            results["prior/" + str(w)] = results[keys[int((risk + w * prior).argmin())]]
        rows.append(results)
    assert len(rows) == 24
    output = {k: round(float(np.mean([r[k] for r in rows])), 8) for k in rows[0]}
    (HERE / "skill_dev_summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print("Verified", len(rows), "development cells", output["adaptive"], max(output.values()))


if __name__ == "__main__":
    main()
