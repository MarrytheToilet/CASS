"""Run a direct or sequential update on a new task given four demonstrations."""

import argparse
import json
from pathlib import Path
import torch
from bank import HookedLM, ALL_TASKS
from cache import load_null, make_dict, GramSolver, LAYERS
from clean_bank import CLEAN
from clean_codes import load_bank, mean_operator, shortlist
from ordered import extract
from adaptive import fold_scores, choose, transform
from chain import probe, choose as path_choice, serve, first
from confidence import needs_search
from v2lib import extract_k
from replay import MODEL


class SkillChain:
    def __init__(self, lm, exclude=None):
        if exclude is not None and exclude not in ALL_TASKS:
            raise ValueError("Unknown excluded library entry")
        self.lm = lm
        self.names = [name for name in ALL_TASKS if name != exclude]
        activations, _ = load_null(CLEAN, self.names, LAYERS)
        self.dictionary = make_dict(activations, LAYERS)
        self.solver = GramSolver(self.dictionary)
        bank = load_bank(lm.device)
        self.mu = mean_operator(bank, self.names)
        self.ops = {k: bank[10][k] for k in self.names}

    @torch.no_grad()
    def fit(self, examples, seed=20, guard=False, narrow=False):
        if (
            len(examples) != 4
            or any(
                len(pair) != 2 or not all(isinstance(v, str) and v.strip() for v in pair)
                for pair in examples
            )
            or len({x for x, _ in examples}) != 4
        ):
            raise ValueError("Expected four distinct inputs with nonempty text answers")
        lm = self.lm
        lm.model.set_attn_implementation("eager")
        try:
            estimate = extract(lm, examples)
        finally:
            lm.model.set_attn_implementation("sdpa")
        loss = fold_scores(lm, estimate["fold"], self.mu, examples)
        mode = choose(loss, "mean", "all")
        self.direct = transform(estimate["full"], self.mu, mode)
        self.path = "adaptive"
        info = {"loss": loss, "mode": mode}
        support = []
        scores = {}
        if not guard or needs_search(info):
            sig = extract_k(lm, examples, LAYERS, seed)
            support = shortlist(self.dictionary, self.solver, sig, seed)["skill"]
            ends = [n for n in self.names if n in support]
            candidates = {n: self.ops[n] for n in ends} if narrow else self.ops
            scores, _ = probe(lm, candidates, ends, examples)
            self.path = path_choice(scores, support, sum(loss["mean/" + mode]) / 4)
        return dict(
            mode=mode,
            endpoint_candidates=support,
            candidates=len(scores),
            selected=self.path,
            loss=loss["mean/" + mode],
        )

    @torch.no_grad()
    def generate(self, inputs):
        if not hasattr(self, "path"):
            raise RuntimeError("Call fit before generate")
        if not inputs or not all(isinstance(x, str) and x.strip() for x in inputs):
            raise ValueError("Expected nonempty input texts")
        active = {"adaptive": self.direct} if self.path == "adaptive" else {}
        result = serve(self.lm, self.ops, [self.path], active, [(x, "") for x in inputs])
        return result[self.path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job", type=Path, help="JSON with examples (four pairs) and inputs (strings)"
    )
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--exclude", choices=ALL_TASKS)
    parser.add_argument("--guard", action="store_true", help="Skip search on confident tasks")
    parser.add_argument(
        "--narrow", action="store_true", help="Restrict both steps to the recovered support"
    )
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    torch.set_num_threads(2)
    chain = SkillChain(HookedLM(MODEL), args.exclude)
    report = chain.fit(job["examples"], args.seed, args.guard, args.narrow)
    texts = chain.generate(job["inputs"])
    print(
        json.dumps({**report, "answers": [first(p) for p in texts]}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
