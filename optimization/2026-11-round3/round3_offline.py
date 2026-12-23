"""Round-3 offline analyses (CPU). Writes round3_results.json.

Uses existing ledgers (night extension_confirm, v2 e1/e2misc/layers) plus the round-3 GPU ledgers
(llama_single, llama_compsupp) and the label-shuffled contrasts in llama_shuffled/.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R3 = Path(__file__).resolve().parent
V2 = R3.parent / '2026-11-v2'
sys.path.insert(0, str(V2))
import analyze_v2 as A  # noqa: E402
from v2lib import (NIGHT, ALL_TASKS, DEV_TASKS, SUITES, SEEDS, make_dict, GramSolver, selected_zlist,  # noqa: E402
                   uncertainty, load_null)
from cass.tasks import TASK_REGISTRY  # noqa: E402
from cass.compound import compound_components  # noqa: E402

LAYERS = [12, 16]
FAM = {n: TASK_REGISTRY[n][1] for n in ALL_TASKS}
OUT = {}


def load():
    df = A.load_all()
    extra = A.records(R3 / 'llama_single.jsonl')
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True) if extra else df


# ---------------- 1. paired CIs ----------------
def paired_cis(df):
    singles = ['icv_L12', 'icv_L16', 'replace_L12', 'replace_L16', 'zonly_L12', 'zonly_L16', 'v2_L12', 'v2_L16']
    dev = {}
    for m in singles:
        t = A.task_table(df[df.task.isin(DEV_TASKS)], 'loto32', [m])
        if t is not None and m in t and len(t) == len(DEV_TASKS):
            dev[m] = float(t[m].mean())
    simple = {m: v for m, v in dev.items() if m.startswith(('icv', 'replace', 'zonly'))}
    best_simple = max(simple, key=simple.get) if simple else None
    out = dict(dev_single_layer=dev, best_simple_single_on_dev=best_simple, comparisons={}, means={})
    rivals = ['icv_pc1', 'replace_prefill', 'zonly', 'zonly_L16', 'v2_L16', 'icl4'] + singles
    for suite in A.SUITE_ORDER:
        out['means'][suite] = A.means(df, suite, ['v2'] + rivals)
        out['comparisons'][suite] = {b: A.compare(df, suite, 'v2', b) for b in rivals}
    return out


# ---------------- shared: recompute codes for every cell ----------------
def recompute_cells(G):
    full = make_dict(G, LAYERS)
    rows = []
    for suite, names in SUITES:
        for name in names:
            D = make_dict(G, LAYERS, exclude=name) if suite == 'loto' else full
            S = GramSolver(D)
            Afull = S.A
            for seed in SEEDS:
                data = torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
                zl = selected_zlist(D, {l: data['null'][l] for l in LAYERS})
                z = np.mean(zl, 0)
                code = S.solve(zl)
                As = np.concatenate([D.bases[n] for n in code.support], 1)
                refit = z - As @ np.linalg.lstsq(As, z, rcond=None)[0]
                spanres = z - Afull @ np.linalg.lstsq(Afull, z, rcond=None)[0]
                nz = np.linalg.norm(z)
                rows.append(dict(suite=suite, task=name, seed=seed, support=list(code.support),
                                 res_pen=float(code.residual), res_refit=float(np.linalg.norm(refit) / nz),
                                 res_span=float(np.linalg.norm(spanres) / nz), disagree=uncertainty(zl),
                                 znorm=float(nz)))
    return pd.DataFrame(rows)


# ---------------- 2. routing signals ----------------
def routing_signals(df, cells):
    acc = df[df.method.isin(['v2', 'icl4'])].pivot_table(index=['suite', 'task', 'seed'], columns='method',
                                                           values='acc').dropna()
    c = cells.set_index(['suite', 'task', 'seed']).join(acc, how='inner')
    signals = {'res_pen': 1, 'res_refit': 1, 'res_span': 1, 'disagree': 1, 'znorm': -1}
    fracs = np.round(np.arange(0, 1.0001, .05), 2)
    out = {}
    for pool, part in [('loto32', c.loc['loto']), ('all57', c)]:
        res = {'curves': {}, 'auc_lift_over_random': {}, 'spearman_with_icl_gain': {}}
        gain = part['icl4'] - part['v2']
        n = len(part)
        base, top = part['v2'].mean(), part['icl4'].mean()
        for s, sign in signals.items():
            order = np.argsort(-sign * part[s].values, kind='stable')
            curve = []
            for f in fracs:
                use = np.zeros(n, bool)
                use[order[:int(round(f * n))]] = True
                curve.append(float(np.where(use, part['icl4'], part['v2']).mean()))
            res['curves'][s] = curve
            rand = base + fracs * (top - base)
            res['auc_lift_over_random'][s] = float(np.mean(np.array(curve) - rand))
            res['spearman_with_icl_gain'][s] = float(pd.Series(sign * part[s].values).corr(
                pd.Series(gain.values), method='spearman'))
        res['curves']['random'] = (base + fracs * (top - base)).tolist()
        res['fractions'] = fracs.tolist()
        res['oracle_auc_lift'] = None
        out[pool] = res
    return out


# ---------------- 3. gate ----------------
def gate_analysis(df):
    raw = [r for r in A.read(V2 / 'llama_e2misc.jsonl') if r['config'] == 'proj_only']
    g = pd.DataFrame([dict(task=r['task'], seed=r['seed'], suite=r['suite'], a=r['uncertainty'], gate=r['gate'],
                           eff=r['uncertainty'] * r['gate']) for r in raw])
    out = {'a_quantiles': g.a.quantile([.1, .25, .5, .75, .9]).round(3).tolist(),
           'g_quantiles': g.gate.quantile([.1, .25, .5, .75, .9]).round(3).tolist(),
           'eff_quantiles': g.eff.quantile([.1, .25, .5, .75, .9]).round(3).tolist(),
           'by_suite_mean_a': g.groupby('suite').a.mean().round(3).to_dict()}
    gt = g.groupby('task')[['a', 'gate', 'eff']].mean()
    corr = {}
    for suite in ['loto32', 'novel15', 'compound10']:
        t = A.task_table(df, suite, ['v2', 'zonly', 'v2_a1', 'v2_nogate'])
        if t is None:
            continue
        j = t.join(gt, how='inner')
        corr[suite] = dict(
            n=int(len(j)),
            spearman_a_vs_gain_over_zonly=float(j.a.corr(j.v2 - j.zonly, method='spearman')),
            spearman_eff_vs_gain_over_zonly=float(j.eff.corr(j.v2 - j.zonly, method='spearman')),
            spearman_a_vs_a1_minus_v2=float(j.a.corr(j.v2_a1 - j.v2, method='spearman')),
            mean_gain_low_a=float((j.v2 - j.zonly)[j.a <= j.a.median()].mean()),
            mean_gain_high_a=float((j.v2 - j.zonly)[j.a > j.a.median()].mean()))
    out['correlations'] = corr
    return out


# ---------------- 4. compound recovery & forced supports ----------------
def compound_analysis(df, cells):
    out = {}
    c = cells[cells.suite == 'compound'].copy()
    c['n_true'] = [len(set(s) & set(compound_components(t))) for t, s in zip(c.task, c.support)]
    acc = df[(df.method == 'v2') & (df.suite == 'compound')].set_index(['task', 'seed']).acc
    c['acc'] = acc.reindex(list(zip(c.task, c.seed))).values
    out['inferred_by_n_true'] = {int(k): dict(cells=int(len(v)), acc=float(v.acc.mean()))
                                 for k, v in c.groupby('n_true')}
    rows = A.read(R3 / 'llama_compsupp.jsonl')
    if rows:
        f = pd.DataFrame([dict(task=r['task'], seed=r['seed'], arm=r['config'], acc=r['acc']) for r in rows])
        f['arm'] = f.arm.str.replace(r'random_support_\d', 'random_support', regex=True)
        t = f.groupby(['task', 'arm']).acc.mean().unstack()
        out['forced_means'] = t.mean().round(4).to_dict()
        out['forced_n_tasks'] = int(len(t))
        out['forced_paired'] = {b: A.paired(t['true_support'], t[b]) for b in ['inferred', 'neighbor_support',
                                                                              'random_support']}
        out['forced_paired_inferred'] = {b: A.paired(t['inferred'], t[b]) for b in ['neighbor_support',
                                                                                  'random_support']}
        out['per_task'] = t.round(3).to_dict(orient='index')
        meta = R3 / 'compsupp_meta.json'
        if meta.exists():
            out['meta'] = json.loads(meta.read_text())
    return out


# ---------------- 5. spectra and held-out reconstruction ----------------
def energy_rank(s, tau=.9):
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, tau) + 1)


def spectra_heldout(G):
    out = {}
    rng = np.random.default_rng(0)
    for l in LAYERS:
        names = list(G[l])
        M = np.stack([G[l][n].mean(0) for n in names], 1)
        u0 = np.linalg.svd(M, full_matrices=False)[0][:, :1]
        rows = {}
        bases = {}
        for n in names:
            X = G[l][n].astype(np.float64)
            X = X - (X @ u0) @ u0.T
            idx = rng.permutation(len(X))
            tr, te = X[idx[:50]], X[idx[50:]]
            s_unc = np.linalg.svd(X, compute_uv=False)
            s_cen = np.linalg.svd(X - X.mean(0), compute_uv=False)
            mu = tr.mean(0)
            U, s, _ = np.linalg.svd(tr.T, full_matrices=False)
            r = min(energy_rank(s), 16)
            bases[n] = (U[:, :r], mu, te)
            rows[n] = dict(rank_unc=energy_rank(s_unc), rank_cen=energy_rank(s_cen),
                           top1_unc=float(s_unc[0] ** 2 / np.sum(s_unc ** 2)),
                           top1_cen=float(s_cen[0] ** 2 / np.sum(s_cen ** 2)), r=r)
        for n in names:
            U, mu, te = bases[n]
            r = U.shape[1]

            def cap(B, Y):
                return float(np.mean(np.sum((Y @ B) ** 2, 1) / np.sum(Y ** 2, 1)))
            Yc = te - mu
            Q = np.linalg.qr(rng.standard_normal((U.shape[0], r)))[0]
            same = [m for m in names if m != n and FAM[m] == FAM[n]]
            diff = [m for m in names if FAM[m] != FAM[n]]

            def other(ms):
                return float(np.mean([cap(bases[m][0][:, :r], te) for m in ms])) if ms else None
            rows[n].update(own_raw=cap(U, te), own_centered=cap(U, Yc), random_raw=cap(Q, te),
                           random_centered=cap(Q, Yc), same_family_raw=other(same), other_family_raw=other(diff))
        t = pd.DataFrame(rows).T
        out[l] = dict(mean=t.mean(numeric_only=True).round(4).to_dict(),
                      median_rank_unc=float(t.rank_unc.median()), median_rank_cen=float(t.rank_cen.median()))
    return out


# ---------------- 6. format control ----------------
def format_control(G):
    folder = R3 / 'llama_shuffled'
    if not folder.exists() or len(list(folder.glob('*.pt'))) < len(ALL_TASKS):
        return None
    out = {}
    S = {l: {} for l in LAYERS}
    C = {l: {} for l in LAYERS}
    for n in ALL_TASKS:
        b = torch.load(folder / f'{n}.pt', weights_only=True)
        for l in LAYERS:
            C[l][n] = b['G_clean'][l].float().numpy()
            S[l][n] = b['G_shuf'][l].float().numpy()
    for l in LAYERS:
        names = ALL_TASKS
        Mc = np.stack([C[l][n].mean(0) for n in names], 1)
        Ms = np.stack([S[l][n].mean(0) for n in names], 1)
        Mm = Mc - Ms
        u0 = np.linalg.svd(Mc, full_matrices=False)[0][:, 0]
        fmt_dir = Ms.mean(1) / np.linalg.norm(Ms.mean(1))
        map_dir = np.linalg.svd(Mm, full_matrices=False)[0][:, 0]
        sim_check = float(np.mean([np.linalg.norm(C[l][n].mean(0) - G[l][n].mean(0)) / np.linalg.norm(G[l][n].mean(0))
                                   for n in names]))

        def u0_share(M):
            return float(np.mean((u0 @ M) ** 2 / np.sum(M ** 2, 0)))

        def fam_ratio(M):
            Md = M - np.outer(u0, u0 @ M)
            V = Md / np.linalg.norm(Md, axis=0, keepdims=True)
            K = V.T @ V
            f = np.array([FAM[n] for n in names])
            same = f[:, None] == f[None, :]
            off = ~np.eye(len(names), dtype=bool)
            return float(K[same & off].mean()), float(K[~same].mean())

        def raw_fam(M):
            V = M / np.linalg.norm(M, axis=0, keepdims=True)
            K = V.T @ V
            f = np.array([FAM[n] for n in names])
            same = f[:, None] == f[None, :]
            off = ~np.eye(len(names), dtype=bool)
            return float(K[same & off].mean()), float(K[~same].mean())
        out[l] = dict(
            clean_vs_dictionary_rel_diff=sim_check,
            cos_u0_mean_shuffled=float(abs(u0 @ fmt_dir)),
            cos_u0_top_pc_mapping=float(abs(u0 @ map_dir)),
            u0_energy_share_clean=u0_share(Mc), u0_energy_share_shuffled=u0_share(Ms),
            u0_energy_share_mapping=u0_share(Mm),
            shuffled_share_of_clean_mean_energy=float(np.mean(
                [(Ms[:, i] @ Mc[:, i]) / (Mc[:, i] @ Mc[:, i]) for i in range(len(names))])),
            family_cos_clean_raw=raw_fam(Mc), family_cos_clean_deshared=fam_ratio(Mc),
            family_cos_mapping_raw=raw_fam(Mm), family_cos_shuffled_raw=raw_fam(Ms),
            mean_pairwise_cos_shuffled=float(np.mean((Ms / np.linalg.norm(Ms, axis=0)).T @
                                                     (Ms / np.linalg.norm(Ms, axis=0)))),
            median_rank_mapping=float(np.median([energy_rank(np.linalg.svd(
                (C[l][n] - S[l][n]) - np.outer((C[l][n] - S[l][n]) @ u0, u0), compute_uv=False)) for n in names])))
    cost = R3 / 'cost.json'
    if cost.exists():
        c = json.loads(cost.read_text())
        pt = pd.DataFrame(c['per_task']).T
        out['cost'] = dict(mine_seconds_total=float(pt.mine_seconds.sum()),
                           mine_seconds_per_task=float(pt.mine_seconds.mean()),
                           mine_tokens_per_task=float(pt.mine_prompt_tokens.mean()),
                           **{k: v for k, v in c.items() if k != 'per_task'})
    return out


# ---------------- 7. Proposition 1 on the current dictionary ----------------
def prop1(G):
    D = make_dict(G, LAYERS)
    names = D.task_names
    B = {n: D.bases[n] for n in names}
    for n in names:
        B[n] = np.linalg.qr(B[n])[0] if not np.allclose(B[n].T @ B[n], np.eye(B[n].shape[1]), atol=1e-4) else B[n]
    q = {n: np.sqrt(B[n].shape[1]) for n in names}
    T = len(names)
    mu = np.zeros((T, T))
    for i, j in combinations(range(T), 2):
        mu[i, j] = mu[j, i] = np.linalg.svd(B[names[i]].T @ B[names[j]], compute_uv=False)[0]
    muB = float(mu.max())
    R = max(q.values()) / min(q.values())
    passes = 0
    best = (np.inf, None)
    for S in combinations(names, 2):
        As = np.concatenate([B[n] for n in S], 1)
        Gm = As.T @ As
        if np.linalg.matrix_rank(Gm) < Gm.shape[0]:
            continue
        M = As @ np.linalg.inv(Gm)
        off = 0
        cols = []
        for n in S:
            r = B[n].shape[1]
            cols.append((slice(off, off + r), q[n]))
            off += r
        theta = 0.
        for j in names:
            if j in S:
                continue
            P = B[j].T @ M
            theta = max(theta, sum(qt * np.linalg.norm(P[:, sl], 2) for sl, qt in cols) / q[j])
        if theta < 1:
            passes += 1
        if theta < best[0]:
            best = (float(theta), list(S))
    comp_pairs = []
    from cass.compound import COMPOUND_REGISTRY
    for cname in COMPOUND_REGISTRY:
        comp_pairs.append(compound_components(cname))
    return dict(max_block_coherence=muB, median_block_coherence=float(np.median(mu[np.triu_indices(T, 1)])),
                R=float(R), global_threshold_s1=float(1 / (R)), global_threshold_s2=float(1 / (2 * R + 1)),
                n_pairs=T * (T - 1) // 2, n_pairs_theta_below_1=passes, best_pair=best,
                ranks={n: int(B[n].shape[1]) for n in names})


def main():
    G, _ = load_null(NIGHT / 'llama_null_activations', ALL_TASKS, LAYERS)
    df = load()
    OUT['paired'] = paired_cis(df)
    print('paired done', flush=True)
    cells = recompute_cells(G)
    night = {(r['task'], r['seed']): r for r in A.read(NIGHT / 'extension_confirm.jsonl') if r['config'] == 'combined'}
    chk = [abs(night[(t, s)]['residual'] - r) < 1e-4 and night[(t, s)]['support'] == sp
           for t, s, r, sp in zip(cells.task, cells.seed, cells.res_pen, cells.support) if (t, s) in night]
    OUT['recompute_matches_ledger'] = dict(n=len(chk), match=int(sum(chk)))
    OUT['routing'] = routing_signals(df, cells)
    OUT['gate'] = gate_analysis(df)
    OUT['compound'] = compound_analysis(df, cells)
    print('compound done', flush=True)
    OUT['spectra'] = spectra_heldout(G)
    OUT['format'] = format_control(G)
    OUT['prop1'] = prop1(G)
    (R3 / 'round3_results.json').write_text(json.dumps(OUT, indent=1, default=float) + '\n')
    print(json.dumps({k: OUT[k] for k in ['recompute_matches_ledger', 'prop1']}, indent=1, default=float))


if __name__ == '__main__':
    main()
