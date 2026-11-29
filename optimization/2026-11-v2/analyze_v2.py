"""Analysis for the 2026-11 CASS v2 resubmission experiments.

Reads the new ledgers in this directory plus re-used confirmation ledgers from
../2026-09-27-night and writes analysis_v2.json, analysis_v2_long.csv and
RESULTS_tables.md (auto-generated tables; RESULTS.md holds the narrative).
Accuracy = task mean over seeds 20/21/22, then mean over tasks; only tasks with
all three seeds for every compared row are used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NIGHT = HERE.parent / '2026-09-27-night'
sys.path[:0] = [str(HERE.parents[1] / 'src'), str(NIGHT)]
from common import DEV_TASKS  # noqa: E402
from robust_metrics import score  # noqa: E402

SEEDS = [20, 21, 22]
METRICS = ['acc', 'lit']
SUITE_ORDER = ['loto32', 'loto20', 'novel15', 'compound10']


def read(path):
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return rows


def records(path, rename=None, prefix='', model='llama31-8b'):
    out = []
    for r in read(path):
        m = r['config']
        if rename is not None:
            if m not in rename:
                continue
            m = rename[m]
        else:
            m = prefix + m
        lit = float(np.mean([score(p, y, r['task'], 'task_case_literal_line')
                             for p, (x, y) in zip(r['predictions'], r['queries'])]))
        out.append(dict(model=model, task=r['task'], seed=r['seed'], method=m, suite=r['suite'],
                        acc=r['acc'], lit=lit, residual=r.get('residual'), uncertainty=r.get('uncertainty'),
                        retrieved=r.get('retrieved')))
    return out


def load_all():
    rec = []
    rec += records(NIGHT / 'extension_confirm.jsonl', {
        'combined': 'v2', 'combined_no_correction': 'zonly', 'icl1': 'icl1', 'icl4': 'icl4', 'zero': 'zero',
        'dictionary_free': 'dictionary_free', 'oneshot': 'oneshot_tier', 'oneshot_no_correction': 'oneshot_tier_zonly'})
    rec += records(NIGHT / 'signature_confirm.jsonl', {'original': 'submitted', 'replace': 'replace_all'})
    rec += records(NIGHT / 'shared_rank_confirm.jsonl',
                   {'rank0': 'old_r0', 'rank1': 'old_r1', 'rank2': 'old_r2', 'rank4': 'old_r4'})
    e1 = {m: m for m in ['icl10', 'naive_avg', 'retrieval', 'anchor_blend', 'recon_only', 'icv_pc1',
                         'replace_prefill', 'oracle', 'oracle_additive']}
    e1.update(v2='v2_rerun', zonly='zonly_rerun')
    rec += records(HERE / 'llama_e1.jsonl', e1)
    for g in ['e2misc', 'shared', 'layers', 'kcurve']:
        rec += records(HERE / f'llama_{g}.jsonl')
    for model in ['qwen3-4b', 'qwen25-3b', 'llama31-8b']:
        rec += records(HERE / f'{model}_v2.jsonl', prefix='e3_', model=model)
    df = pd.DataFrame(rec)
    # shared_rank_confirm used suite 'heldout_known' for the 20 LOTO targets.
    df.loc[df.suite == 'heldout_known', 'suite'] = 'loto'
    assert not df.duplicated(['model', 'task', 'seed', 'method']).any()
    return df


def suite_part(df, suite):
    if suite == 'loto32':
        return df[df.suite == 'loto']
    if suite == 'loto20':
        return df[(df.suite == 'loto') & ~df.task.isin(DEV_TASKS)]
    return df[df.suite == {'novel15': 'novel', 'compound10': 'compound'}[suite]]


def task_table(df, suite, methods, metric='acc', model='llama31-8b'):
    """Task x method table of seed means over complete tasks."""
    part = suite_part(df[(df.model == model) & df.method.isin(methods)], suite)
    if not len(part):
        return None
    t = part.pivot_table(index=['task', 'seed'], columns='method', values=metric)
    t = t.reindex(columns=[m for m in methods if m in t.columns]).dropna()
    counts = t.groupby(level='task').size()
    t = t.loc[t.index.get_level_values('task').isin(counts[counts == 3].index)]
    return t.groupby(level='task').mean()


def means(df, suite, methods, metric='acc', model='llama31-8b'):
    out = {}
    for m in methods:
        t = task_table(df, suite, [m], metric, model)
        if t is not None and m in t:
            out[m] = dict(acc=float(t[m].mean()), n_tasks=int(len(t)))
    return out


def paired(a, b):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(20260927)
    boots = diff[rng.integers(len(diff), size=(50000, len(diff)))].mean(1)
    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
    return dict(n_tasks=int(len(diff)), diff=float(diff.mean()), ci95=np.quantile(boots, [.025, .975]).tolist(),
                p_boot_two_sided=p)


def compare(df, suite, a, b, metric='acc', model='llama31-8b'):
    t = task_table(df, suite, [a, b], metric, model)
    if t is None or a not in t or b not in t or not len(t):
        return None
    return paired(t[a], t[b])


def recovery(df, suite, methods, oracle='oracle', model='llama31-8b', floor=0.1):
    out = {}
    for m in methods:
        t = task_table(df, suite, [m, oracle], 'acc', model)
        if t is None or m not in t or oracle not in t:
            continue
        keep = t[t[oracle] >= floor]
        rho = keep[m] / keep[oracle]
        out[m] = dict(n_tasks=int(len(t)), n_oracle_ge_floor=int(len(keep)), median_rho=float(rho.median()),
                      mean_rho=float(rho.mean()), frac_rho_ge_06=float((rho >= .6).mean()))
    return out


def routing(df, steer='v2', icl='icl4', model='llama31-8b'):
    """Residual-based escalation. Returns per (task, seed) cells for analysis."""
    d = df[(df.model == model) & df.method.isin([steer, icl])]
    cells = d.pivot_table(index=['suite', 'task', 'seed'], columns='method', values=['acc', 'lit'])
    res = d[d.method == steer].set_index(['suite', 'task', 'seed']).residual
    cells = cells.dropna()
    cells['residual'] = res.reindex(cells.index)
    return cells


def routed_scores(cells, tau, metric='acc', steer='v2', icl='icl4'):
    use = cells.residual > tau
    acc = np.where(use, cells[(metric, icl)], cells[(metric, steer)])
    s = pd.Series(acc, index=cells.index).groupby(level='task').mean()
    return s, float(use.mean())


def routing_analysis(df):
    cells = routing(df)
    loto = cells.loc['loto']
    loto.index = pd.MultiIndex.from_tuples([('loto',) + i for i in loto.index], names=cells.index.names)
    taus = np.r_[-np.inf, np.sort(np.unique(cells.residual.values)), np.inf]
    out = {'fixed_0.7': {}, 'nested': {}, 'curve_loto32': []}
    for suite in SUITE_ORDER:
        part = cells.loc[cells.index.get_level_values('task').isin(suite_part(df, suite).task.unique())]
        part = part.loc[part.index.get_level_values('suite') == suite_part(df, suite).suite.iloc[0]]
        s, frac = routed_scores(part, .7)
        sl, _ = routed_scores(part, .7, 'lit')
        out['fixed_0.7'][suite] = dict(acc=float(s.mean()), lit=float(sl.mean()), icl_fraction=frac,
                                       n_tasks=int(s.size))
    for tau in taus:
        s, frac = routed_scores(loto, tau)
        out['curve_loto32'].append(dict(tau=float(tau), acc=float(s.mean()), icl_fraction=frac))

    def select(sub, tol):
        icl_acc = sub[('acc', 'icl4')].groupby(level='task').mean().mean()
        if tol == 'lift':
            # maximize gain over random escalation at the same ICL fraction
            v2_acc = sub[('acc', 'v2')].groupby(level='task').mean().mean()
            best, best_lift = None, -np.inf
            for tau in taus[::-1]:
                s, frac = routed_scores(sub, tau)
                lift = s.mean() - (v2_acc + frac * (icl_acc - v2_acc))
                if lift > best_lift + 1e-12:
                    best, best_lift = float(tau), lift
            return best
        best = None
        for tau in taus[::-1]:  # largest tau = least ICL use first
            s, frac = routed_scores(sub, tau)
            if s.mean() >= icl_acc - tol:
                best = float(tau)
                break
        return best

    tasks = sorted(loto.index.get_level_values('task').unique())
    for tol in [0.02, 0.05, 'lift']:
        key = f'tol{tol}' if tol != 'lift' else 'max_lift_over_random'
        chosen, routed_acc, routed_lit, fracs = {}, [], [], []
        for t in tasks:
            train = loto.loc[loto.index.get_level_values('task') != t]
            test = loto.loc[loto.index.get_level_values('task') == t]
            tau = select(train, tol)
            chosen[t] = tau
            s, frac = routed_scores(test, tau)
            sl, _ = routed_scores(test, tau, 'lit')
            routed_acc.append(float(s.iloc[0]))
            routed_lit.append(float(sl.iloc[0]))
            fracs.append(frac)
        tau_full = select(loto, tol)
        res = {'tolerance_vs_icl4': tol, 'tau_per_heldout_task': chosen, 'tau_full_loto32': tau_full, 'suites': {}}
        acc_by_task = pd.Series(routed_acc, index=tasks)
        lit_by_task = pd.Series(routed_lit, index=tasks)
        for suite in ['loto32', 'loto20']:
            keep = [t for t in tasks if suite == 'loto32' or t not in DEV_TASKS]
            res['suites'][suite] = dict(acc=float(acc_by_task[keep].mean()), lit=float(lit_by_task[keep].mean()),
                                        icl_fraction=float(np.mean([f for t, f in zip(tasks, fracs) if t in keep])),
                                        n_tasks=len(keep), protocol='nested LOTO (tau chosen on the other 31 tasks)')
        for suite, name in [('novel15', 'novel'), ('compound10', 'compound')]:
            part = cells.loc[cells.index.get_level_values('suite') == name]
            s, frac = routed_scores(part, tau_full)
            sl, _ = routed_scores(part, tau_full, 'lit')
            res['suites'][suite] = dict(acc=float(s.mean()), lit=float(sl.mean()), icl_fraction=frac,
                                        n_tasks=int(s.size), protocol='frozen tau from full LOTO32')
        out['nested'][key] = res
    return out


def fmt(x):
    return '—' if x is None else f'{x:.4f}'


def ci(c):
    if c is None:
        return '—'
    return f"{c['diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] p={c['p_boot_two_sided']:.4f} (n={c['n_tasks']})"


def table_md(df, rows, suites=SUITE_ORDER, model='llama31-8b', title=''):
    lines = [f'### {title}', '', '| Row | method key | ' + ' | '.join(
        f'{s} prefix | {s} literal' for s in suites) + ' |',
             '|---|---|' + '---|---|' * len(suites)]
    data = {}
    for label, m in rows:
        cells = []
        for s in suites:
            mm = means(df, s, [m], 'acc', model).get(m)
            ml = means(df, s, [m], 'lit', model).get(m)
            data.setdefault(m, {})[s] = dict(prefix=mm, literal=ml)
            cells.append(f"{fmt(mm['acc']) if mm else '—'} (n={mm['n_tasks'] if mm else 0}) | "
                         f"{fmt(ml['acc']) if ml else '—'}")
        lines.append(f'| {label} | `{m}` | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n', data


E1_ROWS = [('Zero-shot [reused]', 'zero'), ('ICL-1 [reused]', 'icl1'), ('ICL-4 [reused]', 'icl4'),
           ('ICL-10 [new]', 'icl10'), ('Naive averaging (mean of all anchors) [new]', 'naive_avg'),
           ('Retrieval (nearest anchor) [new]', 'retrieval'), ('Anchor blend mu_S [new]', 'anchor_blend'),
           ('Reconstruction only [new]', 'recon_only'), ('ICV-style top PC of z_i [new]', 'icv_pc1'),
           ('z-only / correction off (a=0) [reused]', 'zonly'), ('z-only re-run [new]', 'zonly_rerun'),
           ('Task-vector replacement, prefill [new]', 'replace_prefill'),
           ('Task-vector replacement, all steps [reused]', 'replace_all'),
           ('Submitted CASS operator [reused]', 'submitted'), ('Dictionary-free tuned [reused]', 'dictionary_free'),
           ('CASS v2 [reused]', 'v2'), ('CASS v2 re-run [new]', 'v2_rerun'),
           ('Oracle (own-task signature, v2 operator) [new]', 'oracle'),
           ('Oracle additive only (a=0) [new]', 'oracle_additive')]
E2_ROWS = {
    'E2b/g/h/f/c ablations (pipeline = E1 re-run; compare against `v2_rerun`)': [
        ('CASS v2 re-run (main)', 'v2_rerun'), ('z-only (a=0)', 'zonly_rerun'),
        ('Projection correction only (gamma=0)', 'proj_only'), ('Reconstruction only', 'recon_only'),
        ('Anchor blend', 'anchor_blend'), ('Schedule: every decoding step', 'v2_sched_all'),
        ('Gate a=1', 'v2_a1'), ('Gate a=0.5', 'v2_a05'), ('No cosine gate (g=1)', 'v2_nogate'),
        ('s_max=3', 'v2_smax3'), ('s_max=8', 'v2_smax8'), ('Solver: block-OMP (s<=5)', 'v2_omp'),
        ('Solver: dense least squares', 'v2_lstsq'), ('Solver: nonnegative simplex', 'v2_simplex')],
    'E2e shared rank (new runs: r0 in {0,1,2,4,8}, random rank-1, PC2 only)': [
        ('CASS v2 re-run (r0=1, main)', 'v2_rerun'), ('r0=0', 'shared_r0'), ('r0=1 (sanity)', 'shared_r1'),
        ('r0=2', 'shared_r2'), ('r0=4', 'shared_r4'), ('r0=8', 'shared_r8'),
        ('random rank-1 removed', 'shared_rand1'), ('2nd PC only removed', 'shared_pc2'),
        ('old r0=0 [reused, followup]', 'old_r0'), ('old r0=1 [reused]', 'old_r1'),
        ('old r0=2 [reused]', 'old_r2'), ('old r0=4 [reused]', 'old_r4')],
    'E2a injection layers (re-mined dictionary at 12/14/16 and re-extracted k=4 signatures)': [
        (f'{m} layers {s}', f'{m}_L{s}') for s in ['12', '16', '12-16', '14-16', '12-14-16'] for m in ['v2', 'zonly']],
}
K_ROWS = [(1, 'v2_k1', 'zonly_k1', 'icl_k1'), (2, 'v2_k2', 'zonly_k2', 'icl_k2'), (4, 'v2', 'zonly', 'icl4'),
          (8, 'v2_k8', 'zonly_k8', 'icl_k8')]


def main():
    df = load_all()
    res = {'n_rows': int(len(df)), 'e1': {}, 'e2': {}, 'e3': {}}
    md = ['# Auto-generated tables (analyze_v2.py)', '',
          'Prefix = submitted prefix metric; literal = task_case_literal_line. Seeds 20/21/22; task means then '
          'suite means; n = complete tasks. CIs: paired task bootstrap, 50,000 draws, rng 20260927.', '']
    t, res['e1']['means'] = table_md(df, E1_ROWS, title='E1 main table (Llama-3.1-8B, k=4)')
    md.append(t)

    # sanity: new re-run vs reused confirmation rows
    res['e1']['rerun_sanity'] = {s: {'v2_rerun-v2': compare(df, s, 'v2_rerun', 'v2'),
                                     'zonly_rerun-zonly': compare(df, s, 'zonly_rerun', 'zonly')}
                                 for s in SUITE_ORDER}
    md += ['### E1 re-run sanity (new minus reused)', '', '| suite | v2_rerun − v2 | zonly_rerun − zonly |', '|---|---|---|']
    md += [f"| {s} | {ci(v['v2_rerun-v2'])} | {ci(v['zonly_rerun-zonly'])} |" for s, v in res['e1']['rerun_sanity'].items()]
    md.append('')

    comps = [('v2', 'zonly'), ('v2', 'dictionary_free'), ('v2', 'retrieval'), ('v2', 'icl1'), ('v2', 'submitted'),
             ('v2', 'naive_avg'), ('v2', 'replace_prefill'), ('v2', 'icl4'), ('oracle', 'zero'),
             ('v2_rerun', 'zonly_rerun')]
    res['e1']['comparisons'] = {s: {f'{a}-{b}': compare(df, s, a, b) for a, b in comps} for s in SUITE_ORDER}
    md += ['### E1 paired comparisons (prefix)', '', '| comparison | ' + ' | '.join(SUITE_ORDER) + ' |',
           '|---|' + '---|' * len(SUITE_ORDER)]
    for a, b in comps:
        md.append(f'| {a} − {b} | ' + ' | '.join(ci(res['e1']['comparisons'][s][f'{a}-{b}']) for s in SUITE_ORDER) + ' |')
    md.append('')

    rec_methods = [m for _, m in E1_ROWS if m not in ('oracle',)]
    res['e1']['recovery'] = {s: recovery(df, s, rec_methods) for s in SUITE_ORDER}
    md += ['### E1 recovery vs oracle (rho_t = acc_t / oracle_t, tasks with oracle >= 0.1)', '',
           '| method | ' + ' | '.join(f'{s} median rho | {s} frac rho>=0.6 | {s} n' for s in SUITE_ORDER) + ' |',
           '|---|' + '---|---|---|' * len(SUITE_ORDER)]
    for m in rec_methods:
        cells = []
        for s in SUITE_ORDER:
            r = res['e1']['recovery'][s].get(m)
            cells.append(f"{fmt(r['median_rho'])} | {fmt(r['frac_rho_ge_06'])} | {r['n_oracle_ge_floor']}/{r['n_tasks']}"
                         if r else '— | — | —')
        md.append(f'| `{m}` | ' + ' | '.join(cells) + ' |')
    md.append('')

    try:
        res['e1']['routing'] = r = routing_analysis(df)
        md += ['### E1 routed CASS v2 (residual escalation to ICL-4)', '',
               '| rule | ' + ' | '.join(f'{s} prefix | {s} literal | {s} ICL frac' for s in SUITE_ORDER) + ' |',
               '|---|' + '---|---|---|' * len(SUITE_ORDER)]
        rows = [('fixed residual>0.7 (submitted threshold)', r['fixed_0.7'])]
        for k, v in r['nested'].items():
            rows.append((f"nested-LOTO recalibrated, {k} (full-LOTO32 tau={v['tau_full_loto32']:.4f})", v['suites']))
        for label, d in rows:
            md.append(f'| {label} | ' + ' | '.join(
                f"{fmt(d[s]['acc'])} | {fmt(d[s]['lit'])} | {fmt(d[s]['icl_fraction'])}" if s in d else '— | — | —'
                for s in SUITE_ORDER) + ' |')
        md.append('')
    except Exception as e:  # routing needs complete v2/icl4 cells
        res['e1']['routing_error'] = repr(e)

    for title, rows in E2_ROWS.items():
        t, res['e2'][title] = table_md(df, rows, title=title)
        md.append(t)
        base = rows[0][1]
        md += [f'Paired differences vs `{base}` (prefix):', '', '| row | ' + ' | '.join(SUITE_ORDER) + ' |',
               '|---|' + '---|' * len(SUITE_ORDER)]
        for label, m in rows[1:]:
            md.append(f'| `{m}` | ' + ' | '.join(ci(compare(df, s, m, base)) for s in SUITE_ORDER) + ' |')
        md.append('')

    # k-curve
    md += ['### E2d k-curve: CASS v2(k) vs ICL(k) (k=4 rows reused from confirmation; same nested demos)', '',
           '| k | suite | CASS v2 | z-only | ICL-k | v2 − ICL-k (CI) | v2 − z-only (CI) |', '|---|---|---|---|---|---|---|']
    res['e2']['kcurve'] = {}
    for k, v, z, icl in K_ROWS:
        for s in SUITE_ORDER:
            mv = means(df, s, [v, z, icl])
            entry = dict(means=mv, v2_minus_icl=compare(df, s, v, icl), v2_minus_zonly=compare(df, s, v, z))
            res['e2']['kcurve'][f'k{k}_{s}'] = entry
            g = lambda m: fmt(mv[m]['acc']) + f" (n={mv[m]['n_tasks']})" if m in mv else '—'
            md.append(f'| {k} | {s} | {g(v)} | {g(z)} | {g(icl)} | {ci(entry["v2_minus_icl"])} | '
                      f'{ci(entry["v2_minus_zonly"])} |')
    res['e2']['icl_k1_vs_icl1_sanity'] = {s: compare(df, s, 'icl_k1', 'icl1') for s in SUITE_ORDER}
    res['e2']['oneshot_tier'] = {s: means(df, s, ['oneshot_tier', 'oneshot_tier_zonly', 'v2_k1']) for s in SUITE_ORDER}
    md.append('')

    # E3 cross-model
    md += ['### E3 cross-model table (unified plain-prompt v2 recipe)', '',
           '| model | layers | suite | zero | ICL-1 | ICL-4 | z-only | CASS v2 | oracle | oracle − zero (CI) | '
           'median rho v2 (n) | frac rho>=0.6 | dictionary gain v2 − z-only (CI, p) |', '|' + '---|' * 13]
    e3map = {'llama31-8b': dict(zero='zero', icl1='icl1', icl4='icl4', zonly='zonly', v2='v2', oracle='oracle')}
    for model in ['qwen3-4b', 'qwen25-3b']:
        e3map[model] = {k: f'e3_{k}' for k in ['zero', 'icl1', 'icl4', 'zonly', 'v2', 'oracle']}
    for model, mp in e3map.items():
        scan = HERE / f'{model}_layer_scan.json'
        layers = json.loads(scan.read_text()).get('selected') if scan.exists() else ([12, 16] if model == 'llama31-8b' else None)
        for s in SUITE_ORDER:
            mv = means(df, s, list(mp.values()), model=model)
            if mp['v2'] not in mv:
                continue
            rec = recovery(df, s, [mp['v2']], oracle=mp['oracle'], model=model).get(mp['v2'])
            entry = dict(layers=layers, means={k: mv.get(v) for k, v in mp.items()},
                         oracle_minus_zero=compare(df, s, mp['oracle'], mp['zero'], model=model),
                         gain=compare(df, s, mp['v2'], mp['zonly'], model=model), recovery=rec)
            res['e3'][f'{model}_{s}'] = entry
            g = lambda k: fmt(mv[mp[k]]['acc']) if mp[k] in mv else '—'
            md.append(f"| {model} | {layers} | {s} | {g('zero')} | {g('icl1')} | {g('icl4')} | {g('zonly')} | {g('v2')} | "
                      f"{g('oracle')} | {ci(entry['oracle_minus_zero'])} | "
                      f"{fmt(rec['median_rho']) if rec else '—'} ({rec['n_oracle_ge_floor'] if rec else 0}) | "
                      f"{fmt(rec['frac_rho_ge_06']) if rec else '—'} | {ci(entry['gain'])} |")
    md.append('')

    (HERE / 'analysis_v2.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    long = []
    for model in df.model.unique():
        for s in SUITE_ORDER:
            for metric in METRICS:
                for m, v in means(df, s, sorted(df[df.model == model].method.unique()), metric, model).items():
                    long.append(dict(model=model, suite=s, method=m, metric='prefix' if metric == 'acc' else 'literal',
                                     accuracy=round(v['acc'], 6), n_tasks=v['n_tasks']))
    pd.DataFrame(long).to_csv(HERE / 'analysis_v2_long.csv', index=False)
    (HERE / 'RESULTS_tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
