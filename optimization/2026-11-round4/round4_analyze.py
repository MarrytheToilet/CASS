"""Round-4 analysis: grid ranking on dev, confirm comparisons, routing lift."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R4 = Path(__file__).resolve().parent
sys.path.insert(0, str(R4.parent / '2026-11-v2'))
from v2lib import ALL_TASKS, DEV_TASKS  # noqa


def read(stem):
    p = R4 / f'{stem}.jsonl'
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        r.pop('queries', None); r.pop('predictions', None)
    return pd.DataFrame(rows)


def suite_of(r):
    if r['suite'] != 'loto':
        return r['suite']
    return 'loto'


def boot(diff, n=50000, seed=20260927):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def grid():
    df = read('llama_grid')
    if df.empty:
        return
    t = df.groupby(['config', 'task']).acc.mean().unstack()
    full = t.dropna()
    print('grid: configs complete on all dev tasks', len(full), '/', len(t))
    s = full.mean(1).sort_values(ascending=False)
    print(s.head(25).round(4).to_string())
    print('-- by layer set: best zonly vs best dict mode')
    for ls in ['L16', 'L12-16', 'L14-16', 'L12-14-16']:
        sub = s[[c for c in s.index if c.split('_')[1] == ls]]
        if len(sub):
            print(ls, sub.round(4).to_dict())


def suites(df):
    out = {}
    for suite, cond in [('LOTO32', lambda d: d.suite == 'loto'),
                        ('LOTO20', lambda d: (d.suite == 'loto') & (~d.task.isin(DEV_TASKS))),
                        ('Novel15', lambda d: d.suite == 'novel'), ('Comp10', lambda d: d.suite == 'compound')]:
        out[suite] = df[cond(df)]
    return out


def confirm(pairs):
    df = read('llama_confirm')
    if df.empty:
        return
    for name, d in suites(df).items():
        t = d.groupby(['task', 'config']).acc.mean().unstack()
        print(name, t.mean().round(4).to_dict())
        for a, b in pairs:
            if a in t and b in t:
                x = t[[a, b]].dropna()
                print(f'   {a} - {b}:', tuple(round(v, 4) for v in boot(x[a] - x[b])), 'n', len(x))


def route(cfg):
    df = read('llama_route')
    cf = read('llama_confirm')
    if df.empty:
        return
    rows = [json.loads(l) for l in (R4 / 'llama_route.jsonl').read_text().splitlines() if l.strip()]
    loo = {}
    for r in rows:
        if r['config'].startswith('loo'):
            ys = [y for _, y in r['queries']]
            hits = [p.strip().split('\n')[0].strip().lower().startswith(y.strip().lower()) if y else 0
                    for p, y in zip(r['predictions'], ys)]
            loo[(r['task'], r['seed'], r['config'])] = r['acc']
    icl = df[df.config == 'icl4'].set_index(['task', 'seed']).acc
    steer_src = cf[cf.config == cfg].set_index(['task', 'seed']).acc if not cf.empty and cfg in set(cf.config) else None
    if steer_src is None:
        print('route: no steering accuracies for', cfg)
        return
    keys = [k for k in icl.index if k in steer_src.index]
    rec = []
    for t, s in keys:
        li = loo.get((t, s, 'loo_icl3')); ls_ = loo.get((t, s, f'loo_{cfg}'))
        if li is None or ls_ is None:
            continue
        rec.append(dict(task=t, seed=s, gain=icl[(t, s)] - steer_src[(t, s)], icl=icl[(t, s)],
                        steer=steer_src[(t, s)], sig=li - ls_, sig_steer=-ls_,
                        suite=df[(df.task == t)].suite.iloc[0]))
    R = pd.DataFrame(rec)
    R = R.groupby('task').agg(dict(gain='mean', icl='mean', steer='mean', sig='mean', sig_steer='mean',
                                   suite='first')).reset_index()
    rng = np.random.default_rng(0)
    print('route n tasks', len(R), 'spearman sig', round(R[['sig', 'gain']].corr('spearman').iloc[0, 1], 3),
          'sig_steer', round(R[['sig_steer', 'gain']].corr('spearman').iloc[0, 1], 3))
    for sigcol in ['sig', 'sig_steer']:
        for q in [.25, .5]:
            k = int(round(q * len(R)))
            noise = rng.random(len(R)) * 1e-6
            idx = np.argsort(-(R[sigcol].values + noise))[:k]
            acc = R.steer.values.copy(); acc[idx] = R.icl.values[idx]
            rand = R.steer.mean() + q * R.gain.mean()
            oracle_idx = np.argsort(-R.gain.values)[:k]
            ao = R.steer.values.copy(); ao[oracle_idx] = R.icl.values[oracle_idx]
            print(f'  {sigcol} q={q}: routed {acc.mean():.4f} random {rand:.4f} lift {acc.mean() - rand:+.4f}'
                  f' oracle {ao.mean():.4f}')


if __name__ == '__main__':
    grid()
    if len(sys.argv) > 1:
        cfgs = sys.argv[1].split(',')
        confirm([(c, b) for c in cfgs for b in cfgs if c != b and 'zonly' in b])
        for c in cfgs:
            route(c)
