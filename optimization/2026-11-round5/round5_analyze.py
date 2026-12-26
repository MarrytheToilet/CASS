"""Round-5 analysis: final-gate ablations, mean-centring / rank-1 controls, sensitivity, support tests, cross-model."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R5 = Path(__file__).resolve().parent
OPT = R5.parent
# Read the split without importing the model or loading any tensors.
SPLIT = pd.read_csv(OPT / '2026-11-round4' / 'scores.csv', usecols=['task', 'dev'])
DEV_TASKS = set(SPLIT.loc[SPLIT.dev == 1, 'task'])
SUPPORT_CSV = R5 / 'support_scores.csv'

SEEDS = [20, 21, 22]
CASS, ZM, Z16 = 'full_L12-16_g1.5', 'zonly_L12-16_g1.5', 'zonly_L16_g1.5'


def read(path, keep=()):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            for k in ['queries', 'predictions']:
                if k not in keep:
                    r.pop(k, None)
            rows.append(r)
    return pd.DataFrame(rows)


SUITES = [('LOTO32', lambda d: d.suite == 'loto'),
          ('LOTO20', lambda d: (d.suite == 'loto') & ~d.task.isin(DEV_TASKS)),
          ('Novel15', lambda d: d.suite == 'novel'), ('Comp10', lambda d: d.suite == 'compound')]


def boot(diff, n=50000, seed=20260927):
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), \
        float(2 * min((m <= 0).mean(), (m >= 0).mean()))


def task_means(df, cfg, metric='acc'):
    return df[df.config == cfg].groupby('task')[metric].mean()


def paired(df, a, b, cond, metric='acc'):
    d = df[cond(df)]
    x, y = task_means(d, a, metric), task_means(d, b, metric)
    idx = x.index.intersection(y.index)
    return boot((x[idx] - y[idx]).values) + (len(idx),)


def fmt(t):
    p = 'p<0.001' if t[3] < .001 else f'p={t[3]:.4f}'
    return f'{100 * t[0]:+.1f} [{100 * t[1]:+.1f},{100 * t[2]:+.1f}] {p} n={t[4]}'


def base():
    conf = read(OPT / '2026-11-round4' / 'llama_confirm.jsonl')
    if conf.empty:
        raise FileNotFoundError("Run round4_gpu.py confirm before analyzing the final operator.")
    e1 = read(OPT / '2026-11-v2' / 'llama_e1.jsonl')
    if e1.empty:
        # Fresh runs can analyze all current ablations without the historical controls.
        return conf
    e1 = e1[e1.config.isin(['recon_only', 'anchor_blend', 'oracle'])]
    return pd.concat([conf, e1], ignore_index=True)


def suite_means(df, cfgs):
    out = {}
    for c in cfgs:
        out[c] = [df[cond(df) & (df.config == c)].groupby('task').acc.mean().mean() for _, cond in SUITES]
    return pd.DataFrame(out, index=[s for s, _ in SUITES]).T


def llama_groups():
    b = base()
    frames = [b] + [read(R5 / f'llama_{g}.jsonl') for g in ['ablate', 'repr', 'sens']]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    cfgs = [CASS, ZM, 'proj_only', 'recon_only', 'anchor_blend', 'r0_0', 'r0_2', 'r0_4', 'r0_8', 'rand1', 'pc2',
            'omp', 'simplex', 'lstsq', 'smax3', 'smax8', 'sched_all', 'mc_full', 'mc_zonly', 'r1_full', 'r1_zonly']
    cfgs = [c for c in cfgs if c in set(df.config)]
    counts = df.groupby('config').size()
    print('== suite means (rows)')
    t = suite_means(df, cfgs)
    t['rows'] = [counts.get(c, 0) for c in t.index]
    print(t.round(3).to_string())
    print('== paired vs CASS / controls')
    pairs = [(c, CASS) for c in cfgs if c not in [CASS]] + \
            [('mc_full', 'mc_zonly'), ('r1_full', 'r1_zonly'), ('mc_full', ZM), ('mc_zonly', ZM), ('r1_full', ZM)]
    for a, bb in pairs:
        if a in set(df.config) and bb in set(df.config):
            print(f'{a} - {bb}:', ' | '.join(f'{s} ' + fmt(paired(df, a, bb, c)) for s, c in SUITES))
    if 'sched_all' in set(df.config):
        sa = read(R5 / 'llama_ablate.jsonl')
        for m in ['literal', 'prefix', 'literal_line']:
            if m in sa.columns:
                print('sched_all', m, [round(sa[c(sa) & (sa.config == 'sched_all')].groupby('task')[m].mean().mean(), 3)
                                       for _, c in SUITES])
    sens = [c for c in sorted(set(df.config)) if ('_k' in c or '_L' in c) and c.split('_')[0] in ['full', 'zonly']
            and '_g' not in c]
    print('== sensitivity (full, gain over zonly)')
    for c in sens:
        if not c.startswith('full'):
            continue
        z = 'zonly' + c[4:]
        if z not in set(df.config):
            continue
        acc = [df[cond(df) & (df.config == c)].groupby('task').acc.mean().mean() for _, cond in SUITES]
        print(c, ' | '.join(f'{s} {a:.3f} ' + fmt(paired(df, c, z, cond)) for (s, cond), a in zip(SUITES, acc)))
    return df


def support_scores():
    df = read(R5 / 'llama_compsupp.jsonl')
    if df.empty:
        raise FileNotFoundError("Run round5_gpu.py compsupp or use the support_snapshot command.")
    df['both'] = [int(set(t).issubset(s)) if c == 'inferred' else None
                  for c, t, s in zip(df.config, df.truth, df.inferred_support)]
    return df[['task', 'seed', 'config', 'acc', 'residual', 'rank_coherence_matched', 'both']]


def compsupp(df):
    inferred = df[df.config == 'inferred']
    required = {'inferred', 'true_support', 'neighbor_support', *(f'random_support_{i}' for i in range(3))}
    if (inferred.task.nunique() != 10 or df.duplicated(['task', 'seed', 'config']).any()
            or not all(set(s) == set(SEEDS) for _, s in inferred.groupby('task').seed)
            or not all(required <= set(c) for _, c in df.groupby(['task', 'seed']).config)
            or df.acc.isna().any() or inferred.both.isna().any()):
        raise ValueError("Incomplete or duplicated compound scores")
    print('== compsupp: rows', len(df))
    print(f"Both constituents selected: {int(inferred.both.sum())}/{len(inferred)}")
    arms = ['inferred', 'true_support', 'neighbor_support']
    rnd = df[df.config.str.startswith('random_support')].groupby(['task', 'seed']).acc.mean().rename('random')
    cell = df[df.config.isin(arms)].pivot_table(index=['task', 'seed'], columns='config', values='acc').join(rnd)
    res = df[df.config.isin(arms) | df.config.str.startswith('random')].copy()
    res['arm'] = res.config.where(~res.config.str.startswith('random'), 'random')
    print('accuracy', cell.groupby('task').mean().mean().round(3).to_dict())
    print('residual', res.groupby('arm').residual.mean().round(2).to_dict())
    tm = cell.groupby('task').mean()
    for a, b in [('inferred', 'random'), ('true_support', 'random'), ('inferred', 'true_support'),
                 ('true_support', 'neighbor_support'), ('inferred', 'neighbor_support')]:
        print(f'{a}-{b}', fmt(boot((tm[a] - tm[b]).values) + (len(tm),)))
    w = df[df.config.str.startswith('wrong')].copy()
    w['normed'] = w.config.str.contains('norm')
    w = w[w.rank_coherence_matched.eq(True)]
    inf = df[df.config == 'inferred'].set_index(['task', 'seed']).acc
    # Use exactly the task and seed pairs for which a matched substitution exists.
    scores = pd.read_csv(OPT / '2026-11-round4' / 'scores.csv', float_precision='round_trip')
    controls = scores.set_index(['task', 'seed'], verify_integrity=True).loc[inf.index]
    if controls.z_only.isna().any() or not np.allclose(controls.cass, inf, rtol=0, atol=1e-10):
        raise ValueError('Compound runs do not match the fixed-operator controls')
    for normed in [False, True]:
        x = w[w.normed == normed].groupby(['task', 'seed']).acc.mean()
        if not normed:
            z = controls.loc[x.index, 'z_only']
            gain = (inf.loc[x.index] - z).groupby('task').mean()
            mean, lo, hi, _ = boot(gain)
            print(f'Matched z-only ({len(gain)} tasks, {len(z)} cells): '
                  f'{z.groupby("task").mean().mean():.3f}, '
                  f'inferred gain {100*mean:+.2f} [{100*lo:.2f},{100*hi:.2f}] pp')
        d = (inf.reindex(x.index) - x).groupby('task').mean()
        print('wrong', 'norm' if normed else 'raw', 'tasks', list(d.index), 'mean wrong acc',
              round(x.groupby('task').mean().mean(), 3), 'inferred on same',
              round(inf.reindex(x.index).groupby('task').mean().mean(), 3), fmt(boot(d.values) + (len(d),)))


def xmodel():
    print('== cross-model (LOTO32)')
    b = base()
    units = []
    rows = {}
    for model, folder in [('llama31-8b', None), ('qwen3-4b', 'v2'), ('qwen3-8b', 'round2'), ('llama32-3b-it', 'round2')]:
        if model == 'llama31-8b':
            d = b[b.suite == 'loto']
            cmap = dict(full=CASS, zonly=ZM, oracle='oracle')
        else:
            new = read(R5 / f'{model}_final.jsonl')
            if new.empty:
                continue
            old = read(OPT / f'2026-11-{folder}' / f'{model}_v2.jsonl')
            d = pd.concat([new, old[old.config.isin(['zonly', 'oracle', 'icl4'])]], ignore_index=True)
            d = d[d.suite == 'loto']
            cmap = dict(full='full', zonly='zonly', oracle='oracle', icl4='icl4')
        p = d.pivot_table(index=['task', 'seed'], columns='config', values='acc')
        p = p.rename(columns={v: k for k, v in cmap.items()})[list(cmap)]
        if p.isna().any().any() or len(p) < 96:
            print(model, 'incomplete', len(p))
            continue
        tm = p.groupby('task').mean()
        g = boot((tm.full - tm.zonly).values) + (len(tm),)
        rows[model] = dict(oracle=tm.oracle.mean(), full=tm.full.mean(), zonly=tm.zonly.mean(),
                           headroom=(tm.oracle - tm.zonly).mean(), gain=g)
        for task, grp in p.groupby(level='task'):
            v = grp.droplevel('task')
            gains = v.full - v.zonly
            folds = [gains.drop(s).mean() for s in SEEDS if v.oracle[s] - v.zonly[s] > .1]
            if folds:
                units.append(dict(model=model, task=task, gain=float(np.mean(folds))))
    for m, r in rows.items():
        print(m, {k: round(v, 3) for k, v in r.items() if k != 'gain'}, 'gain', fmt(r['gain']))
    u = pd.DataFrame(units)
    for m, grp in u.groupby('model', sort=False):
        print('high-headroom', m, fmt(boot(grp.gain.values) + (len(grp),)))
    cl = u.groupby('task').gain.agg(['sum', 'count'])
    rng = np.random.default_rng(20260927)
    dr = rng.integers(len(cl), size=(50000, len(cl)))
    s = cl['sum'].to_numpy()[dr].sum(1) / cl['count'].to_numpy()[dr].sum(1)
    print('pooled', len(u), 'pairs', len(cl), 'tasks', round(100 * u.gain.mean(), 2), np.round(100 * np.quantile(s, [.025, .975]), 2),
          'positive models', sum(grp.gain.mean() > 0 for _, grp in u.groupby('model')))


def xmodel_final():
    """Final operator across models: c chosen on development targets; writes xmodel_final.json for the figure."""
    b = base()
    suites = [('loto32', lambda d: d.suite == 'loto'), ('loto20', lambda d: (d.suite == 'loto') & ~d.task.isin(DEV_TASKS)),
              ('novel15', lambda d: d.suite == 'novel'), ('compound10', lambda d: d.suite == 'compound')]
    out = {}
    for model, folder in [('llama31-8b', None), ('qwen3-4b', 'v2'), ('qwen3-8b', 'round2'), ('llama32-3b-it', 'round2')]:
        if model == 'llama31-8b':
            d = b.replace({'config': {CASS: 'full', ZM: 'zonly'}})
            c, cfg, sel = 1., 'full', {}
        else:
            new = read(R5 / f'{model}_final.jsonl')
            old = read(OPT / f'2026-11-{folder}' / f'{model}_v2.jsonl')
            d = pd.concat([new, old[old.config.isin(['zonly', 'oracle'])]], ignore_index=True)
            dev = d[(d.suite == 'loto') & d.task.isin(DEV_TASKS)].pivot_table(index='task', columns='config', values='acc')
            sel = {k: float((dev[k] - dev.zonly).mean()) for k in ['full_c0.25', 'full_c0.5', 'full']}
            cfg = max(sel, key=sel.get)
            c = float(cfg.split('_c')[1]) if '_c' in cfg else 1.
        for s, cond in suites:
            tm = d[cond(d)].pivot_table(index='task', columns='config', values='acc')
            res = {}
            for name, col in [('cass', cfg), ('c1', 'full')]:
                diff = (tm[col] - tm.zonly).values
                m, lo, hi, p = boot(diff)[:4]
                res[name] = dict(acc=float(tm[col].mean()), diff=m, ci95=[lo, hi], p_boot_two_sided=p)
            out[f'{model}_{s}'] = dict(c=c, dev_selection=sel, zonly=float(tm.zonly.mean()), oracle=float(tm.oracle.mean()),
                                      n_tasks=len(tm), **res)
            print(model, s, 'c', c, 'zonly', round(tm.zonly.mean(), 3), 'oracle', round(tm.oracle.mean(), 3),
                  'cass', round(res['cass']['acc'], 3), 'gain', fmt(boot((tm[cfg] - tm.zonly).values) + (len(tm),)),
                  '| c=1', fmt(boot((tm['full'] - tm.zonly).values) + (len(tm),)))
    json.dump(out, open(R5 / 'xmodel_final.json', 'w'), indent=1)


if __name__ == '__main__':
    what = sys.argv[1:] or ['llama', 'compsupp', 'xmodel']
    if 'xmodel_final' in what:
        xmodel_final()
    if 'llama' in what:
        llama_groups()
    if 'compsupp' in what:
        compsupp(support_scores())
    if 'support_snapshot' in what:
        compsupp(pd.read_csv(SUPPORT_CSV, float_precision='round_trip'))
    if 'export_support' in what:
        scores = support_scores()
        compsupp(scores)
        scores.to_csv(SUPPORT_CSV, index=False)
    if 'xmodel' in what:
        xmodel()
