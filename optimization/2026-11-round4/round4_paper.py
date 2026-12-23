"""Numbers for the paper from round-4 ledgers: suite means, recovery, gate stats, LOO routing."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R4 = Path(__file__).resolve().parent
sys.path.insert(0, str(R4.parent / '2026-11-v2'))
from v2lib import DEV_TASKS  # noqa

CASS, ZM, Z16, OLD = 'full_L12-16_g1.5', 'zonly_L12-16_g1.5', 'zonly_L16_g1.5', 'c1_L12-16_g1.5'
SUITES = [('LOTO32', lambda d: d.suite == 'loto'),
          ('LOTO20', lambda d: (d.suite == 'loto') & ~d.task.isin(DEV_TASKS)),
          ('Novel15', lambda d: d.suite == 'novel'), ('Comp10', lambda d: d.suite == 'compound')]


def read(path, keep=()):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            r.pop('queries', None); r.pop('predictions', None)
            rows.append(r)
    return pd.DataFrame(rows)


def boot(d, n=50000):
    d = np.asarray(d)
    m = d[np.random.default_rng(20260927).integers(0, len(d), (n, len(d)))].mean(1)
    return f'{d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}, {np.percentile(m, 97.5):+.4f}]'


cf = read(R4 / 'llama_confirm.jsonl')
rt = read(R4 / 'llama_route.jsonl')
e1 = read(R4.parent / '2026-11-v2' / 'llama_e1.jsonl')
e1 = e1[e1.config == 'oracle'][['task', 'seed', 'acc']].rename(columns=dict(acc='oracle'))
icl = rt[rt.config == 'icl4'][['task', 'seed', 'acc']].rename(columns=dict(acc='icl4'))
cells = cf.pivot_table(index=['task', 'seed', 'suite'], columns='config', values='acc').reset_index()
cells = cells.merge(icl, on=['task', 'seed']).merge(e1, on=['task', 'seed'], how='left')
for c in ['loo_icl3', f'loo_{CASS}']:
    x = rt[rt.config == c][['task', 'seed', 'acc']].rename(columns=dict(acc=c))
    cells = cells.merge(x, on=['task', 'seed'])
cells['sig'] = cells['loo_icl3'] - cells[f'loo_{CASS}']
res = cf[cf.config == CASS][['task', 'seed', 'residual', 'gate']]
cells = cells.merge(res, on=['task', 'seed'])

print('== suite means, recovery (median CASS/oracle over tasks with oracle>=0.1)')
for name, cond in SUITES:
    d = cells[cond(cells)]
    t = d.groupby('task').mean(numeric_only=True)
    keep = t[t.oracle >= .1]
    print(name, 'n', len(t), {k: round(t[k].mean(), 4) for k in [CASS, ZM, Z16, OLD, 'icl4', 'oracle']},
          'recovery', round((keep[CASS] / keep.oracle).median(), 3), 'old', round((keep[OLD] / keep.oracle).median(), 3))
    for b in [ZM, Z16, OLD]:
        print('   CASS -', b, boot(t[CASS] - t[b]))

g = cells.gate
print('== gate g: median %.2f, 10-90%% %.2f-%.2f' % (g.median(), g.quantile(.1), g.quantile(.9)))

print('== routing, cell-level rule sig > tau')
for tau in [-0.01, 0.0, 0.25, 0.5]:
    out = []
    for name, cond in SUITES:
        d = cells[cond(cells)]
        use = d.sig > tau
        acc = np.where(use, d.icl4, d[CASS])
        out.append(f'{name} {pd.Series(acc).groupby(d.task.values).mean().mean():.3f} ({use.mean():.2f})')
    print(' tau', tau, ' | '.join(out))
print('== icl4 mean per suite', {n: round(cells[c(cells)].groupby('task').icl4.mean().mean(), 3) for n, c in SUITES})


def matched(d, signal, sign=1):
    """Mean gain over random choice at f=0,.05..1 (points) and Spearman with the ICL-4 gain, cell-level."""
    gain = (d.icl4 - d[CASS]).values
    s = sign * d[signal].values + np.random.default_rng(1).random(len(d)) * 1e-9
    order = np.argsort(-s)
    lifts = []
    for f in np.arange(0, 1.0001, .05):
        k = int(round(f * len(d)))
        lifts.append(gain[order[:k]].sum() / len(d) - f * gain.mean())
    rho = pd.Series(s).corr(pd.Series(gain), method='spearman')
    return 100 * np.mean(lifts), rho


print('== matched-budget signals (cell level)')
allc = cells
for sig, sign in [('sig', 1), ('residual', 1)]:
    a = matched(cells[cells.suite == 'loto'], sig, sign)
    b = matched(allc, sig, sign)
    print(f' {sig}: LOTO32 gain {a[0]:+.2f} rho {a[1]:.2f} | all gain {b[0]:+.2f} rho {b[1]:.2f}')
