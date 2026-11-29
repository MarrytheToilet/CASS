"""Predeclared fresh-data confirmation of fixed-routing CASS versus z-only."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cass.tasks import ALL_TASKS, synthetic_tasks, load_task, zs_prompt, icl_prompt
from cass.dictionary import build_multilayer_dictionary
from cass.pipeline import code_for, ops_for, z_list_from_Z
from cass.extract import extract_fewshot_z
from cass.evaluate import exact_match

LAYERS = [12, 16]
SEEDS = [20, 21, 22]
PREP = ROOT/'optimization/2026-10-09-neural-ablation/artifacts/prepared.pt'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(p, data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(p)


def prepare():
    records=[]
    for cohort,names in [('LOTO32',ALL_TASKS),('Novel15',list(synthetic_tasks()))]:
        routes={r['task']:r['route'] for r in csv.DictReader((ROOT/f'rebuttal/2026-09-27/{"loto" if cohort=="LOTO32" else "novel"}_fixed_route_per_task.csv').open())}
        for ti,name in enumerate(names):
            task=load_task(name)
            rng=np.random.default_rng(2026100900+ti+(100 if cohort=='Novel15' else 0))
            pool=[task.dict_pool[i] for i in rng.permutation(len(task.dict_pool))]
            assert len(pool)>=80, (name,len(pool))
            demos,queries=pool[:30],pool[30:80]
            prior={x for x,_ in task.eval_queries+task.fewshot_pool}
            assert not ({x for x,_ in demos+queries}&prior)
            examples={str(seed):[demos[i] for i in np.random.default_rng(100*seed+4).choice(30,4,replace=False)] for seed in SEEDS}
            records.append(dict(cohort=cohort,task=name,route=routes[name],examples=examples,queries=queries,
                                provenance='Fresh items from original dictionary pool; target skill excluded in LOTO, absent from Novel dictionary.'))
    protocol=dict(model='llama31-8b',layers=LAYERS,seeds=SEEDS,queries_per_task=50,
                  methods=['cass','z_only','replace'],gamma=1,beta=2,alpha_max=1,k=4,n_reps=6,
                  greedy_tokens=8,case_sensitive=True,threshold=5.125,
                  selection='No fitting or parameter selection on these fresh evaluation data.',
                  primary='CASS versus z-only with original task routes and identical replacement outputs.',
                  secondary='Steering-only and common per-seed routing using frozen norm threshold.',
                  uncertainty='Paired bootstrap of task means over the three fixed seeds; 20,000 resamples.',
                  prepared_sha256=sha(PREP),records=records)
    output=HERE/'protocol.json'
    if output.exists():assert json.loads(output.read_text())==json.loads(json.dumps(protocol))
    else:write(output,protocol)
    print('Prepared disjoint examples/queries for 47 tasks, three fresh seeds.',flush=True)


def evaluate(shard):
    from cass.models import HookedLM
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(shard)
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert sha(PREP)==protocol['prepared_sha256']
    data=torch.load(PREP,map_location='cpu',weights_only=True)
    G={l:{n:data['layers'][l]['raw'][i].numpy() for i,n in enumerate(ALL_TASKS)} for l in LAYERS}
    novelD=build_multilayer_dictionary(G,r0=1)
    hlm=HookedLM('llama31-8b')
    out=HERE/f'evaluation_{shard}.jsonl'
    done={}
    if out.exists():
        for line in out.read_text().splitlines():
            row=json.loads(line); key=(row['task'],row['seed'],row['method'])
            assert key not in done
            done[key]=row
    cache=HERE/'signatures';cache.mkdir(exist_ok=True)
    with out.open('a') as f:
        for ti,rec in enumerate(protocol['records']):
            if ti%2!=shard:continue
            name=rec['task']
            D=novelD if rec['cohort']=='Novel15' else build_multilayer_dictionary({l:{n:g for n,g in G[l].items() if n!=name} for l in LAYERS},r0=1)
            assert name not in D.task_names
            for seed in SEEDS:
                ex=rec['examples'][str(seed)]
                zpath=cache/f'{name}_s{seed}.pt'
                if zpath.exists():Z=torch.load(zpath,map_location='cpu',weights_only=True)
                else:
                    Z=extract_fewshot_z(hlm,ex,seed=seed,batch_size=8)
                    torch.save(Z,zpath)
                zl=z_list_from_Z(D,Z);z=np.mean(zl,axis=0);code=code_for(D,zl)
                for method in protocol['methods']:
                    if (name,seed,method) in done:continue
                    if method=='replace':
                        prompts=[icl_prompt([e for i,e in enumerate(ex) if i!=j],x) for j,(x,_) in enumerate(ex)]
                        h=hlm.last_token_hiddens(prompts,batch_size=4)
                        ops=[]
                        for l in LAYERS:
                            v=h[:,l].mean(0).to('cuda')
                            def op(h,vec=v):return vec.unsqueeze(0).expand_as(h).clone()
                            ops.append(op)
                    else:
                        ops,_=ops_for(D,code,1.,2.,1.,delta_vec=z,injection='additive' if method=='z_only' else 'affine')
                    start=time.perf_counter()
                    preds=hlm.generate([zs_prompt(x) for x,_ in rec['queries']],max_new_tokens=8,batch_size=25,op=ops,layer=LAYERS)
                    ledger=[dict(input=x,target=y,prediction=p,correct=exact_match(p,y,case_sensitive=True)) for (x,y),p in zip(rec['queries'],preds)]
                    row=dict(cohort=rec['cohort'],task=name,seed=seed,method=method,
                             accuracy=float(np.mean([r['correct'] for r in ledger])),predictions=ledger,
                             support=code.support,residual=float(code.residual),znorm=float(np.linalg.norm(z)),
                             original_route=rec['route'],threshold_route='replace' if np.linalg.norm(z)<5.125 else 'compose',
                             seconds=time.perf_counter()-start,physical_gpu=shard,
                             protocol_sha256=sha(HERE/'protocol.json'),signature_sha256=sha(zpath))
                    f.write(json.dumps(row)+'\n');f.flush()
                    print(name,seed,method,row['accuracy'],flush=True)
    write(HERE/f'done_{shard}.json',dict(complete=True,ledger_sha256=sha(out)))


def interval(delta):
    rng=np.random.default_rng(20261009)
    b=np.mean(np.asarray(delta)[rng.integers(0,len(delta),(20000,len(delta)))],axis=1)
    return dict(mean=float(np.mean(delta)),ci95=np.quantile(b,[.025,.975]).tolist())


def summarize():
    protocol=json.loads((HERE/'protocol.json').read_text())
    rows=[]
    for shard in [0,1]:
        p=HERE/f'evaluation_{shard}.jsonl'
        assert json.loads((HERE/f'done_{shard}.json').read_text())['ledger_sha256']==sha(p)
        rows.extend(json.loads(x) for x in p.read_text().splitlines())
    index={(r['task'],r['seed'],r['method']):r for r in rows}
    assert len(index)==len(rows)==47*3*3
    for row in rows:
        assert row['protocol_sha256']==sha(HERE/'protocol.json')
        assert len(row['predictions'])==50
        assert row['accuracy']==np.mean([exact_match(p['prediction'],p['target'],case_sensitive=True) for p in row['predictions']])
    result=dict(protocol_sha256=sha(HERE/'protocol.json'),ledger_sha256={str(i):sha(HERE/f'evaluation_{i}.jsonl') for i in [0,1]},cohorts={})
    for cohort in ['LOTO32','Novel15']:
        records=[r for r in protocol['records'] if r['cohort']==cohort]
        result['cohorts'][cohort]={}
        for mode in ['steering','original_routes','threshold_routes']:
            tasks=[]
            for rec in records:
                scores={'cass':[],'z_only':[]}
                for seed in SEEDS:
                    for method in scores:
                        row=index[rec['task'],seed,method]
                        route='compose' if mode=='steering' else row['original_route' if mode=='original_routes' else 'threshold_route']
                        selected=index[rec['task'],seed,'replace'] if route=='replace' else row
                        scores[method].append(selected['accuracy'])
                tasks.append(dict(task=rec['task'],**{m:float(np.mean(v)) for m,v in scores.items()}))
            result['cohorts'][cohort][mode]=dict(cass=float(np.mean([r['cass'] for r in tasks])),z_only=float(np.mean([r['z_only'] for r in tasks])),paired_difference=interval([r['cass']-r['z_only'] for r in tasks]),per_task=tasks)
    write(HERE/'summary.json',result)
    print(json.dumps({k:{m:{a:b for a,b in x.items() if a!='per_task'} for m,x in v.items()} for k,v in result['cohorts'].items()},indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','evaluate','summarize']);p.add_argument('--shard',type=int,choices=[0,1])
    a=p.parse_args()
    if a.stage=='evaluate':evaluate(a.shard)
    else:{'prepare':prepare,'summarize':summarize}[a.stage]()
