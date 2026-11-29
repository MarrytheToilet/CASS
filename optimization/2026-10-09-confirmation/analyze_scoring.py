"""Audit primary scores and retain the original-paper scoring sensitivity."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
from cass.evaluate import exact_match

data=HERE/'remote_results'
protocol=json.loads((HERE/'protocol.json').read_text())
reported=json.loads((data/'summary.json').read_text())
rows=[]
for i in [0,1]:rows.extend(json.loads(x) for x in (data/f'evaluation_{i}.jsonl').read_text().splitlines())
index={(r['task'],r['seed'],r['method']):r for r in rows}
assert len(index)==len(rows)==47*3*3
out=dict(protocol_sha256=hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest(),
         selection='Primary unchanged; legacy case-insensitive scoring is a sensitivity, not a selection criterion.',
         results={},n_predictions=0)
for row in rows:
    rec=next(r for r in protocol['records'] if r['task']==row['task'])
    assert [(p['input'],p['target']) for p in row['predictions']]==[tuple(p) for p in rec['queries']]
    assert len(row['predictions'])==50
    assert row['accuracy']==np.mean([exact_match(p['prediction'],p['target'],True) for p in row['predictions']])
    out['n_predictions']+=len(row['predictions'])
for strict in [True,False]:
    label='primary_case_sensitive' if strict else 'legacy_case_insensitive'
    out['results'][label]={}
    for cohort in ['LOTO32','Novel15']:
        records=[r for r in protocol['records'] if r['cohort']==cohort]
        tasks=[]
        for rec in records:
            v={m:[] for m in ['cass','z_only']}
            for seed in protocol['seeds']:
                for method in v:
                    row=index[rec['task'],seed,'replace' if rec['route']=='replace' else method]
                    v[method].append(float(np.mean([exact_match(p['prediction'],p['target'],strict) for p in row['predictions']])))
            tasks.append(dict(task=rec['task'],**{m:float(np.mean(a)) for m,a in v.items()}))
        delta=np.array([r['cass']-r['z_only'] for r in tasks]);rng=np.random.default_rng(20261009)
        b=delta[rng.integers(0,len(tasks),(20000,len(tasks)))].mean(1)
        result=dict(cass=float(np.mean([r['cass'] for r in tasks])),z_only=float(np.mean([r['z_only'] for r in tasks])),
                    difference=float(delta.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),per_task=tasks)
        if strict:
            reference=reported['cohorts'][cohort]['original_routes']
            np.testing.assert_allclose([result['cass'],result['z_only'],result['difference'],*result['ci95']],
                                       [reference['cass'],reference['z_only'],reference['paired_difference']['mean'],*reference['paired_difference']['ci95']],atol=1e-12)
        out['results'][label][cohort]=result
out['primary_audit_passed']=True
(HERE/'scoring_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({label:{c:{k:v for k,v in r.items() if k!='per_task'} for c,r in cohorts.items()} for label,cohorts in out['results'].items()},indent=2))
