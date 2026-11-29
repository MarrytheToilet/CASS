"""Analysis for the round-2 experiments (library-size curve, extra models, multi-token probe).

Re-uses ../2026-11-v2/analyze_v2.py (ledger reading, task tables, paired bootstrap with
50,000 draws / rng 20260927, oracle recovery). Accuracy = task mean over seeds 20/21/22, then
mean over tasks (libsize: then mean over the 3 random subsets). Writes RESULTS_tables.md,
analysis_round2.json, libsize_curve.csv, xmodel.csv, multitoken.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / '2026-11-v2'
sys.path.insert(0, str(V2))
import analyze_v2 as A  # noqa: E402
from robust_metrics import score  # noqa: E402

SEEDS = [20, 21, 22]
fmt = lambda x: f'{x:.3f}'  # noqa: E731


def ci(e):
    if e is None:
        return '—'
    return f"{e['diff']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] p={e['p_boot_two_sided']:.3f} (n={e['n_tasks']})"


# ---------------------------------------------------------------- library size
def libsize(res, md):
    rows = []
    for r in A.read(HERE / 'llama_libsize.jsonl'):
        lit = float(np.mean([score(p, y, r['task'], 'task_case_literal_line')
                             for p, (x, y) in zip(r['predictions'], r['queries'])]))
        rows.append(dict(task=r['task'], seed=r['seed'], suite=r['suite'], method=r['method'], m=r['m'],
                         subset=r['subset_seed'], acc=r['acc'], lit=lit, support=len(r['support']),
                         residual=r['residual']))
    for r in A.read(V2 / 'llama_e1.jsonl'):
        if r['config'] not in ('v2', 'zonly') or r['suite'] not in ('loto', 'novel'):
            continue
        lit = float(np.mean([score(p, y, r['task'], 'task_case_literal_line')
                             for p, (x, y) in zip(r['predictions'], r['queries'])]))
        rows.append(dict(task=r['task'], seed=r['seed'], suite=r['suite'], method=r['config'],
                         m=31 if r['suite'] == 'loto' else 32, subset='full', acc=r['acc'], lit=lit,
                         support=len(r['support']), residual=r['residual']))
    df = pd.DataFrame(rows)
    if not len(df):
        return
    assert not df.duplicated(['task', 'seed', 'suite', 'method', 'm', 'subset']).any()
    # per-task CSV (seed means)
    pt = df.groupby(['m', 'subset', 'suite', 'method', 'task'])[['acc', 'lit']].mean().reset_index()
    pt.to_csv(HERE / 'libsize_curve.csv', index=False, float_format='%.4f')
    res['libsize'] = {}
    md += ['### Library-size curve (Llama-3.1-8B, CASS v2 operator, k=4)', '',
           'm = number of library tasks in the dictionary (random subsets, subset seeds 0/1/2, each with demo seeds '
           '20/21/22). m=31 (LOTO32) / m=32 (Novel15) = existing E1 run, single full library. '
           'acc = task mean over seeds, mean over tasks, then mean over subsets (± = SD across the 3 subset means). '
           'Gain = CASS v2 − z-only, per task averaged over subsets × seeds, paired task bootstrap (50,000). '
           '|S| = mean support size, rho = mean relative coding residual ||z − D c|| / ||z||.', '',
           '| suite | m | CASS v2 prefix | z-only prefix | CASS v2 literal | gain v2 − z-only (CI, p) | '
           'literal gain (CI, p) | mean abs(S) | mean rho | n tasks |', '|' + '---|' * 10]
    for suite in ['loto', 'novel']:
        for m in sorted(df.m.unique()):
            part = df[(df.suite == suite) & (df.m == m)]
            if not len(part):
                continue
            t = part.pivot_table(index=['task', 'subset', 'seed'], columns='method', values=['acc', 'lit']).dropna()
            cnt = t.groupby(level='task').size()
            need = 3 * part.subset.nunique()
            t = t.loc[t.index.get_level_values('task').isin(cnt[cnt == need].index)]
            if not len(t):
                continue
            sub_means = t.groupby(level=['subset', 'task']).mean().groupby(level='subset').mean()
            task_means = t.groupby(level='task').mean()
            gain = A.paired(task_means[('acc', 'v2')], task_means[('acc', 'zonly')])
            lgain = A.paired(task_means[('lit', 'v2')], task_means[('lit', 'zonly')])
            v2rows = part[part.method == 'v2']
            entry = dict(n_tasks=int(len(task_means)), n_subsets=int(part.subset.nunique()),
                         v2=float(sub_means[('acc', 'v2')].mean()), zonly=float(sub_means[('acc', 'zonly')].mean()),
                         v2_sd_subsets=float(sub_means[('acc', 'v2')].std(ddof=1)) if len(sub_means) > 1 else 0.,
                         zonly_sd_subsets=float(sub_means[('acc', 'zonly')].std(ddof=1)) if len(sub_means) > 1 else 0.,
                         v2_lit=float(sub_means[('lit', 'v2')].mean()), zonly_lit=float(sub_means[('lit', 'zonly')].mean()),
                         per_subset_v2=sub_means[('acc', 'v2')].to_dict(),
                         per_subset_zonly=sub_means[('acc', 'zonly')].to_dict(),
                         gain=gain, lit_gain=lgain, support=float(v2rows.support.mean()),
                         residual=float(v2rows.residual.mean()), residual_median=float(v2rows.residual.median()))
            res['libsize'][f'{suite}_m{m}'] = entry
            sd = lambda k: f" ± {entry[k + '_sd_subsets']:.3f}" if entry['n_subsets'] > 1 else ''  # noqa: E731
            md.append(f"| {suite} | {m} | {fmt(entry['v2'])}{sd('v2')} | {fmt(entry['zonly'])}{sd('zonly')} | "
                      f"{fmt(entry['v2_lit'])} | {ci(gain)} | {ci(lgain)} | {entry['support']:.2f} | "
                      f"{entry['residual']:.3f} | {entry['n_tasks']} |")
    md.append('')


# ---------------------------------------------------------------- cross-model
MODELS = ['llama31-8b', 'qwen3-4b', 'qwen3-8b', 'llama32-3b-it']


def xmodel(res, md):
    df = A.load_all()
    extra = []
    for model in ['qwen3-8b', 'llama32-3b-it']:
        extra += A.records(HERE / f'{model}_v2.jsonl', prefix='e3_', model=model)
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True) if extra else df
    res['xmodel'] = {}
    csv = []
    md += ['### Cross-model table (unified plain-prompt v2 recipe, k=4, seeds 20/21/22)', '',
           'Rows for llama31-8b and qwen3-4b are the existing 2026-11-v2 numbers (recomputed here); qwen3-8b and '
           'llama32-3b-it are new. rho_t = acc_t(CASS v2) / acc_t(oracle) over tasks with oracle >= 0.1.', '',
           '| model | layers | suite | zero | ICL-1 | ICL-4 | z-only | CASS v2 | oracle | oracle − zero (CI) | '
           'median rho v2 (n) | frac rho>=0.6 | dictionary gain v2 − z-only (CI, p) |', '|' + '---|' * 13]
    for model in MODELS:
        if model == 'llama31-8b':
            mp = dict(zero='zero', icl1='icl1', icl4='icl4', zonly='zonly', v2='v2', oracle='oracle')
        else:
            mp = {k: f'e3_{k}' for k in ['zero', 'icl1', 'icl4', 'zonly', 'v2', 'oracle']}
        scan = None
        for d in [HERE, V2]:
            if (d / f'{model}_layer_scan.json').exists():
                scan = json.loads((d / f'{model}_layer_scan.json').read_text())
                break
        layers = scan['selected'] if scan else [12, 16]
        for s in A.SUITE_ORDER:
            mv = A.means(df, s, list(mp.values()), model=model)
            if mp['v2'] not in mv:
                continue
            rec = A.recovery(df, s, [mp['v2']], oracle=mp['oracle'], model=model).get(mp['v2'])
            entry = dict(layers=layers, means={k: mv.get(v) for k, v in mp.items()},
                         oracle_minus_zero=A.compare(df, s, mp['oracle'], mp['zero'], model=model),
                         gain=A.compare(df, s, mp['v2'], mp['zonly'], model=model),
                         v2_minus_icl1=A.compare(df, s, mp['v2'], mp['icl1'], model=model), recovery=rec)
            res['xmodel'][f'{model}_{s}'] = entry
            g = lambda k: fmt(mv[mp[k]]['acc']) if mp[k] in mv else '—'  # noqa: E731
            md.append(f"| {model} | {layers} | {s} | {g('zero')} | {g('icl1')} | {g('icl4')} | {g('zonly')} | "
                      f"{g('v2')} | {g('oracle')} | {ci(entry['oracle_minus_zero'])} | "
                      f"{fmt(rec['median_rho']) if rec else '—'} ({rec['n_oracle_ge_floor'] if rec else 0}) | "
                      f"{fmt(rec['frac_rho_ge_06']) if rec else '—'} | {ci(entry['gain'])} |")
            for k, v in mp.items():
                if v in mv:
                    csv.append(dict(model=model, suite=s, method=k, acc=mv[v]['acc'], n_tasks=mv[v]['n_tasks'],
                                    median_rho=rec['median_rho'] if (rec and k == 'v2') else np.nan))
            gn = entry['gain']
            if gn:
                csv.append(dict(model=model, suite=s, method='gain_v2_minus_zonly', acc=gn['diff'],
                                n_tasks=gn['n_tasks'], median_rho=np.nan, ci_lo=gn['ci95'][0], ci_hi=gn['ci95'][1],
                                p=gn['p_boot_two_sided']))
    md.append('')
    pd.DataFrame(csv).to_csv(HERE / 'xmodel.csv', index=False, float_format='%.4f')
    headroom(df, res, md)
    scans = []
    for model in ['qwen3-8b', 'llama32-3b-it']:
        p = HERE / f'{model}_layer_scan.json'
        if p.exists():
            sc = json.loads(p.read_text())
            top = sorted(sc['pairs'].items(), key=lambda kv: -kv[1]['score'])[:3]
            scans.append(f"- {model}: candidates {sc['candidates']}, selected {sc['selected']}; top-3 pairs "
                         + ', '.join(f"{k} ({v['score']:.3f})" for k, v in top))
    if scans:
        md += ['Layer-pair scans (oracle injection on antonym / country-capital / english-french few-shot pools):', '']
        md += scans + ['']


def headroom(df, res, md):
    """Rotate the selection seed, then keep one gain per eligible model/task pair."""
    rows = []
    for model in MODELS:
        methods = (['v2_rerun', 'zonly_rerun', 'oracle'] if model == 'llama31-8b'
                   else ['e3_v2', 'e3_zonly', 'e3_oracle'])
        selected = df[(df.model == model) & (df.suite == 'loto') & df.method.isin(methods)]
        scores = selected.pivot(index=['task', 'seed'], columns='method', values='acc')
        for task, group in scores.groupby(level='task'):
            values = group.droplevel('task').loc[SEEDS, methods]
            if values.isna().any().any():
                raise ValueError(f'Incomplete headroom comparison for {model}/{task}')
            cass, zonly, oracle = (values[m] for m in methods)
            gains = cass - zonly
            folds = [gains.drop(seed).mean() for seed in SEEDS if oracle[seed] - zonly[seed] > 0.1]
            if folds:
                rows.append(dict(model=model, task=task, gain=float(np.mean(folds))))

    units = pd.DataFrame(rows)
    models = {model: A.paired(group.gain, np.zeros(len(group)))
              for model, group in units.groupby('model')}
    # Resample task identities jointly across models, preserving their varying multiplicity.
    clusters = units.groupby('task').gain.agg(['sum', 'count'])
    rng = np.random.default_rng(20260927)
    draws = rng.integers(len(clusters), size=(50000, len(clusters)))
    samples = clusters['sum'].to_numpy()[draws].sum(1) / clusters['count'].to_numpy()[draws].sum(1)
    pooled = dict(n_tasks=len(clusters), n_model_task_pairs=len(units), diff=float(units.gain.mean()),
                  ci95=np.quantile(samples, [.025, .975]).tolist())
    res['headroom'] = dict(models=models, pooled=pooled)
    md.extend(['### Correction gain on high-headroom LOTO tasks', '',
               'Select when oracle minus z-only exceeds 0.1 on one seed. Average correction gains on the other two seeds, '
               'rotate all three selection seeds, and average qualifying folds within each model/task pair. '
               'The Llama-3.1 comparison uses both rerun arms. The pooled interval resamples task identities across models.', '',
               '| Model | Eligible pairs | Mean gain | 95% CI |', '|---|---:|---:|---|'])
    for model in MODELS:
        v = models[model]
        md.append(f"| {model} | {v['n_tasks']} | {v['diff']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] |")
    md.extend([f"| Pooled ({len(clusters)} distinct tasks) | {len(units)} | {pooled['diff']:+.4f} | "
               f"[{pooled['ci95'][0]:+.4f}, {pooled['ci95'][1]:+.4f}] |", ''])


# ---------------------------------------------------------------- multi-token
MT_METHODS = ['zero', 'icl1', 'icl4', 'zonly', 'v2', 'oracle', 'oracle_additive']
MT_METRICS = ['prefix', 'full', 'words', 'f1']


def multitoken(res, md):
    rows = A.read(HERE / 'llama_multitoken.jsonl')
    if not rows:
        return
    df = pd.DataFrame([dict(task=r['task'], seed=r['seed'], method=r['config'], residual=r['residual'],
                            support=len(r['support']), **{k: r[k] for k in MT_METRICS}) for r in rows])
    cnt = df.groupby(['task', 'method']).size()
    df = df[df.set_index(['task', 'method']).index.isin(cnt[cnt == 3].index)]
    tm = df.groupby(['task', 'method'])[MT_METRICS].mean()
    tm.reset_index().to_csv(HERE / 'multitoken.csv', index=False, float_format='%.4f')
    res['multitoken'] = dict(per_task=json.loads(tm.reset_index().to_json(orient='records')), paired={})
    methods = [m for m in MT_METHODS if m in tm.index.get_level_values('method')]
    md += ['### Multi-token-answer probe (Llama-3.1-8B, frozen 32-skill dictionary, k=4, max_new_tokens 24)', '',
           'full = whitespace-normalised first line equals the target (full-answer exact match = literal-line); '
           'words = punctuation-stripped word sequence of the first line equals the target; prefix = submitted '
           'first-words metric; F1 = word-level token F1 of the first line. Case-sensitive only for mt-title-case. '
           'Task mean over seeds 20/21/22.', '']
    for metric in ['full', 'f1', 'prefix']:
        md += [f'**{metric}**', '', '| task | ' + ' | '.join(methods) + ' |', '|' + '---|' * (len(methods) + 1)]
        for task in sorted(tm.index.get_level_values('task').unique()):
            md.append(f'| {task} | ' + ' | '.join(fmt(tm.loc[(task, m), metric]) if (task, m) in tm.index else '—'
                                                for m in methods) + ' |')
        t = tm[metric].unstack('method').dropna()
        md.append(f'| **mean (n={len(t)})** | ' + ' | '.join(fmt(t[m].mean()) for m in methods) + ' |')
        md.append('')
    for metric in ['full', 'f1']:
        t = tm[metric].unstack('method').dropna()
        for a, b in [('v2', 'zonly'), ('v2', 'zero'), ('v2', 'icl1'), ('v2', 'icl4'), ('oracle', 'v2')]:
            if a in t and b in t:
                res['multitoken']['paired'][f'{metric}:{a}-{b}'] = A.paired(t[a], t[b])
    md += ['| paired (task bootstrap) | full | F1 |', '|---|---|---|']
    for a, b in [('v2', 'zonly'), ('v2', 'zero'), ('v2', 'icl1'), ('v2', 'icl4'), ('oracle', 'v2')]:
        md.append(f"| {a} − {b} | {ci(res['multitoken']['paired'].get(f'full:{a}-{b}'))} | "
                  f"{ci(res['multitoken']['paired'].get(f'f1:{a}-{b}'))} |")
    # termination: among first-words-correct answers, how many lines end cleanly at the answer
    md += ['', 'Clean termination under prefill-only injection: P(full | prefix) = fraction of first-words-correct '
           'answers whose first line contains nothing beyond the target.', '',
           '| method | P(full given prefix) | prefix | full |', '|---|---|---|---|']
    for m in methods:
        p = df[df.method == m]
        pre, fu = p.prefix.mean(), p.full.mean()
        md.append(f'| {m} | {fmt(fu / pre) if pre else "—"} | {fmt(pre)} | {fmt(fu)} |')
    v2 = df[df.method == 'v2']
    md += ['', f'CASS v2 coding residual on probe tasks: mean {v2.residual.mean():.3f}, '
           f'mean support {v2.support.mean():.2f}.', '']


def main():
    res, md = {}, ['# Auto-generated round-2 tables (analyze_round2.py)', '']
    libsize(res, md)
    xmodel(res, md)
    multitoken(res, md)
    (HERE / 'analysis_round2.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    (HERE / 'RESULTS_tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
