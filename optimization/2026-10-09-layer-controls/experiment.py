"""Predeclared neighboring-layer controls, original 8-task LOTO protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cass.tasks import ALL_TASKS,load_task,zs_prompt
from cass.dictionary import build_multilayer_dictionary
from cass.pipeline import code_for,ops_for,z_list_from_Z
from cass.evaluate import exact_match

TASKS=['antonym','present-past','country-capital','person-sport','english-french','next-item','choose-first-of-list','animal-from-list']
LAYERS=[10,12,14,16,18]
CONFIGS=[[12],[16],[10,16],[12,14],[12,16],[14,16],[16,18],[12,14,16]]
PACK=HERE/'artifacts/prepared.pt'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()


def prepare():
    if PACK.exists():
        assert sha(PACK)==json.loads((HERE/'protocol.json').read_text())['prepared_sha256']
        return
    PACK.parent.mkdir(exist_ok=True)
    raw={l:{} for l in LAYERS};sources={};signatures={}
    for name in ALL_TASKS:
        p=ROOT/f'results/llama31-8b/activations/{name}.pt'
        G=torch.load(p,map_location='cpu',weights_only=False)['G']
        sources[str(p.relative_to(ROOT))]=sha(p)
        for l in LAYERS:raw[l][name]=G[:,l].clone()
    for name in TASKS:
        for seed in [0,1,2]:
            p=ROOT/f'results/llama31-8b/zcache/{name}_k4_s{seed}.pt'
            signatures[f'{name}|{seed}']=torch.load(p,map_location='cpu',weights_only=True).float()
            sources[str(p.relative_to(ROOT))]=sha(p)
    torch.save(dict(raw=raw,signatures=signatures),PACK)
    protocol=dict(tasks=TASKS,seeds=[0,1,2],configs=CONFIGS,query_count=25,case_sensitive=False,
                  target_excluded=True,gamma=1,beta=2,alpha_max=1,n_reps=6,greedy_tokens=8,
                  purpose='Compare fixed default against neighboring pairs; retain all configurations, no claim of exhaustive optimality.',
                  prepared_sha256=sha(PACK),source_sha256=sources)
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Packed frozen original activations and signatures.',flush=True)


def evaluate(shard):
    from cass.models import HookedLM
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(shard)
    prepare()
    data=torch.load(PACK,map_location='cpu',weights_only=True)
    hlm=HookedLM('llama31-8b')
    out=HERE/f'evaluation_{shard}.jsonl';done=set()
    if out.exists():
        for line in out.read_text().splitlines():
            r=json.loads(line);key=(r['task'],r['seed'],r['layers'])
            assert key not in done;done.add(key)
    with out.open('a') as f:
        for ti,name in enumerate(TASKS):
            if ti%2!=shard:continue
            query=load_task(name).eval_queries[:25]
            for layers in CONFIGS:
                D=build_multilayer_dictionary({l:{n:g.float().numpy() for n,g in data['raw'][l].items() if n!=name} for l in layers},r0=1)
                for seed in [0,1,2]:
                    tag='+'.join(map(str,layers))
                    if (name,seed,tag) in done:continue
                    Z=data['signatures'][f'{name}|{seed}'];zl=z_list_from_Z(D,Z)
                    code=code_for(D,zl);ops,_=ops_for(D,code,1.,2.,1.,delta_vec=np.mean(zl,axis=0))
                    start=time.perf_counter()
                    preds=hlm.generate([zs_prompt(x) for x,_ in query],max_new_tokens=8,batch_size=25,op=ops,layer=layers)
                    ledger=[dict(input=x,target=y,prediction=p,correct=exact_match(p,y,False)) for (x,y),p in zip(query,preds)]
                    row=dict(task=name,seed=seed,layers=tag,accuracy=float(np.mean([r['correct'] for r in ledger])),
                             predictions=ledger,support=code.support,seconds=time.perf_counter()-start,physical_gpu=shard,
                             protocol_sha256=sha(HERE/'protocol.json'))
                    f.write(json.dumps(row)+'\n');f.flush()
                    print(name,seed,tag,row['accuracy'],flush=True)
    (HERE/f'done_{shard}.json').write_text(json.dumps(dict(complete=True,sha256=sha(out)))+'\n')


def summarize():
    rows=[]
    for shard in [0,1]:
        p=HERE/f'evaluation_{shard}.jsonl'
        assert json.loads((HERE/f'done_{shard}.json').read_text())['sha256']==sha(p)
        rows.extend(json.loads(x) for x in p.read_text().splitlines())
    idx={(r['task'],r['seed'],r['layers']):r for r in rows}
    assert len(idx)==len(rows)==len(TASKS)*3*len(CONFIGS)
    for r in rows:
        assert len(r['predictions'])==25
        assert r['accuracy']==np.mean([exact_match(p['prediction'],p['target'],False) for p in r['predictions']])
    values={'+'.join(map(str,c)):[np.mean([idx[t,s,'+'.join(map(str,c))]['accuracy'] for s in [0,1,2]]) for t in TASKS] for c in CONFIGS}
    summary=dict(protocol_sha256=sha(HERE/'protocol.json'),task_count=8,seeds=[0,1,2],configurations={})
    for tag,v in values.items():
        d=np.array(v)-np.array(values['12+16']);rng=np.random.default_rng(20261009)
        boot=d[rng.integers(0,8,(20000,8))].mean(1)
        summary['configurations'][tag]=dict(mean=float(np.mean(v)),per_task=dict(zip(TASKS,v)),minus_default=dict(mean=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()))
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v['mean'] for k,v in summary['configurations'].items()},indent=2))


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','evaluate','summarize']);p.add_argument('--shard',type=int,choices=[0,1]);a=p.parse_args()
    if a.stage=='evaluate':evaluate(a.shard)
    else:{'prepare':prepare,'summarize':summarize}[a.stage]()
