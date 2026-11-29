"""Shared helpers for the 2026-11 CASS-v2 resubmission runs.

Re-uses the frozen 2026-09-27-night code (common.py, variant_ops.py, ...) unchanged;
everything new (ledgers, caches) is written to this directory only.
"""
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

NEW = Path(__file__).resolve().parent
NIGHT = NEW.parent / '2026-09-27-night'
sys.path.insert(0, str(NIGHT))
from common import ALL_TASKS, DEV_TASKS, make_dict, generate  # noqa: E402
from efficient_ops import selected_hiddens, selected_zlist  # noqa: E402
from fast_solver import GramSolver  # noqa: E402
from variant_ops import OperatorFactory  # noqa: E402
from cass.evaluate import accuracy  # noqa: E402
from cass.solver import SparseCode  # noqa: E402
from cass.dictionary import (SkillDictionary, MultiLayerDictionary, rank_by_energy,  # noqa: E402
                             build_multilayer_dictionary)
from cass.tasks import (load_task, synthetic_tasks, zs_prompt, icl_prompt,  # noqa: E402
                        build_pair_prompts, build_fewshot_pair_prompts)
from cass.compound import COMPOUND_REGISTRY, load_compound  # noqa: E402

NOVEL = list(synthetic_tasks())
COMPOUND = list(COMPOUND_REGISTRY)
SUITES = [('loto', ALL_TASKS), ('novel', NOVEL), ('compound', COMPOUND)]
SEEDS = [20, 21, 22]
MAIN = dict(kind='context_residual', null_fraction=1.0, correction='uncertainty', gamma=1.5,
            schedule='prefill', layers=[12, 16])


def get_task(name):
    return load_compound(name) if name in COMPOUND_REGISTRY else load_task(name)


class Ledger:
    def __init__(self, stem):
        self.path = NEW / f'{stem}.jsonl'
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.done.add((row['task'], row['seed'], row['config']))
        self.file = self.path.open('a')

    def has(self, task, seed, config):
        return (task, seed, config) in self.done

    def add(self, task, seed, config, queries, preds, **extra):
        row = dict(task=task, seed=seed, config=config, n=len(queries),
                   acc=accuracy(preds, [y for _, y in queries], case_sensitive='+' in task),
                   queries=queries, predictions=preds, **extra)
        self.file.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.file.flush()
        self.done.add((task, seed, config))
        return row['acc']


def demos(task, seed, k):
    """Nested demonstration sets: k<=4 is a prefix of the frozen 4-demo draw
    (k=1 equals the ICL-1 demo used before); k>4 appends extra demos drawn from
    the remaining few-shot pool with a separate generator."""
    pool = task.fewshot_pool
    idx = list(np.random.default_rng(100 * seed + 4).choice(len(pool), 4, replace=False))
    if k <= 4:
        return [pool[i] for i in idx[:k]]
    rest = [i for i in range(len(pool)) if i not in idx]
    extra = list(np.random.default_rng(100 * seed + 8).permutation(rest))
    assert len(rest) >= k - 4, (len(pool), k)
    return [pool[i] for i in idx + extra[:k - 4]]


def extract_k(hlm, examples, layers, seed, n_reps=6):
    """signature_confirm.extract generalised to k demonstrations (identical for k=4)."""
    k = len(examples)
    pp, pc = build_fewshot_pair_prompts(examples, random.Random(9000 + seed), n_reps=n_reps)
    hp = selected_hiddens(hlm, pp + pc, layers, batch_size=24)
    hz = selected_hiddens(hlm, [zs_prompt(x) for x, y in examples], layers, batch_size=4)
    n = k * n_reps
    raw = {l: (h[:n] - h[n:]).reshape(k, n_reps, -1).mean(1) for l, h in hp.items()}
    null = {l: h[:n].reshape(k, n_reps, -1).mean(1) - hz[l] for l, h in hp.items()}
    out = dict(raw=raw, null=null)
    if k >= 2:
        rp = [icl_prompt([e for i, e in enumerate(examples) if i != j], x) for j, (x, y) in enumerate(examples)]
        out['replace'] = selected_hiddens(hlm, rp, layers, batch_size=4)
    return out


def mine_null(hlm, task, layers):
    """Same recipe as signature_dev.py (100 ten-shot pairs from dict_pool, Random(7000))."""
    pp, _ = build_pair_prompts(task.dict_pool, 100, 10, random.Random(7000))
    p0 = [zs_prompt(task.dict_pool[i % len(task.dict_pool)][0]) for i in range(100)]
    hp = selected_hiddens(hlm, pp, layers, batch_size=16)
    hz = selected_hiddens(hlm, p0, layers, batch_size=25)
    return dict(G_by_layer={l: (hp[l] - hz[l]).half() for l in layers},
                clean_mean={l: hp[l].mean(0) for l in layers}, n_pairs=100, n_shots=10)


def uncertainty(zl):
    if len(zl) < 2:
        return 1.0  # no agreement evidence with a single demonstration
    V = np.asarray(zl)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    k = len(V)
    return float(np.clip(1 - (V @ V.T)[np.triu_indices(k, 1)].mean(), 0, 1))


class GateFactory(OperatorFactory):
    """OperatorFactory with an optional override of the cosine gate g."""
    def __init__(self, D, code, zlist, clean, gate=None):
        super().__init__(D, code, zlist, clean)
        if gate is not None:
            self.gate = float(gate)


def oracle_factory(D, name, clean):
    """Own-task steering: d = mu^Delta_t (task's deshared mean null contrast), support {t}."""
    r = D.bases[name].shape[1]
    code = SparseCode({name: np.ones(r)}, [name], D.anchors[name].copy(), 0., 0.)
    return OperatorFactory(D, code, [D.anchors[name]], clean)


def additive_ops(D, vec, gamma):
    ops = []
    for l in D.layers:
        v = torch.as_tensor(D.split(vec)[l], device='cuda', dtype=torch.float32)
        def op(h, d=v, g=gamma):
            return h.float() + g * d
        ops.append(op)
    return ops, list(D.layers)


def replace_ops(vecs):
    ops = []
    for v in vecs:
        v = v.to('cuda').float()
        def op(h, vec=v):
            return vec.unsqueeze(0).expand_as(h).clone()
        ops.append(op)
    return ops


def target_norm(D, code):
    w = np.array([np.linalg.norm(code.coeffs[n]) for n in code.support])
    w = w / w.sum()
    return float(sum(a * np.linalg.norm(D.anchors[n]) for a, n in zip(w, code.support)))


def build_dict_custom(G_by_task, U0_fn, tau=.9, r_max=16):
    """build_dictionary with a caller-supplied shared subspace U0 = U0_fn(task-mean matrix)."""
    names = list(G_by_task)
    means = np.stack([G_by_task[n].mean(0) for n in names], axis=1).astype(np.float64)
    U0 = U0_fn(means)
    D = SkillDictionary(task_names=names, U0=U0)
    for i, n in enumerate(names):
        G = G_by_task[n].astype(np.float64).T
        G_t = G - U0 @ (U0.T @ G) if U0.shape[1] else G
        U, s, _ = np.linalg.svd(G_t, full_matrices=False)
        r = rank_by_energy(s, tau, r_max)
        D.bases[n] = U[:, :r]
        D.anchors[n] = G_t.mean(1)
        D.spectra[n] = s
        D.raw_means[n] = means[:, i]
    return D


def make_dict_variant(G, layers, exclude=None, variant='r1', s_cap=16):
    """variant: rK (top-K PCs of task means removed), rand1 (random unit direction), pc2 (2nd PC only)."""
    sub = {l: {n: a for n, a in G[l].items() if n != exclude} for l in layers}
    if variant.startswith('r') and variant[1:].isdigit():
        return build_multilayer_dictionary(sub, r0=int(variant[1:]), r_max=s_cap)
    per = {}
    for l in layers:
        if variant == 'rand1':
            def fn(M, l=l):
                v = np.random.default_rng(1000 + l).standard_normal((M.shape[0], 1))
                return v / np.linalg.norm(v)
        elif variant == 'pc2':
            def fn(M):
                return np.linalg.svd(M, full_matrices=False)[0][:, 1:2]
        else:
            raise ValueError(variant)
        per[l] = build_dict_custom(sub[l], fn)
    return MultiLayerDictionary(per)


def load_null(folder, names, layers):
    G = {l: {} for l in layers}
    clean = {}
    for n in names:
        b = torch.load(Path(folder) / f'{n}.pt', weights_only=True)
        for l in layers:
            G[l][n] = b['G_by_layer'][l].float().numpy()
        clean[n] = {l: b['clean_mean'][l].float().numpy() for l in layers}
    return G, clean
