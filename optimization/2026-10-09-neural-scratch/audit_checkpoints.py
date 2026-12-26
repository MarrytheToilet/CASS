"""CPU audit of retrieved fit checkpoints against held-out reconstruction scores."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backup-root',type=Path,default=Path(__file__).resolve().parents[3] / Path('CASS-artifacts/2026-10-09/server'))
    ap.add_argument('--available',action='store_true',help='Audit completed downloads while remaining checkpoints transfer.')
    a=ap.parse_args()
    torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('neural_controls',HERE/'experiment.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    base=a.backup_root/'optimization/2026-10-09-neural-scratch'
    prep=base/'artifacts/prepared.pt'
    data=torch.load(prep,map_location='cpu',weights_only=True)
    checks=[]
    for kind in ['linear','nonlinear']:
        for seed in [0,1,2]:
            for layer in [12,16]:
                stem=f'{kind}_l{layer}_s{seed}'
                checkpoint=base/'artifacts'/f'{stem}.pt'
                if a.available and not checkpoint.exists():continue
                report_path=(HERE/'remote_results'/f'{stem}.json') if a.available else (base/f'{stem}.json')
                report=json.loads(report_path.read_text())
                assert report['prepared_sha256']==m.sha(prep)
                assert report['checkpoint_sha256']==m.sha(checkpoint)
                assert report['initializer']=='random' and report['selected_step']>0
                selected=min(report['candidates'],key=lambda r:r['validation_nmse'])
                assert report['selected_lr']==selected['lr'] and report['selected_step']==selected['best_step']
                best=min(selected['history'],key=lambda r:r['validation_nmse'])
                assert best['step']==report['selected_step']
                block=data['layers'][layer]
                x=m.deshare(block['raw'],block['u_train'])/block['scale_train'].clamp_min(1e-12)
                test=m.pick_rows(x,data['splits']['test'])
                net=m.BatchedAE(block['basis_train'],block['ranks'],kind=='nonlinear',seed)
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                net.load_state_dict(state['selected_train70_state'])
                with torch.no_grad():
                    pred=net(test)
                    got=m.metrics(pred,test)
                    nonlinear_ratio=float((net(test*2)-pred*2).norm()/(pred.norm()*2+1e-12))
                assert nonlinear_ratio < 1e-6 if kind=='linear' else nonlinear_ratio > 1e-3
                np.testing.assert_allclose(got['per_task_nmse'],report['test70_model']['per_task_nmse'],atol=2e-5,rtol=2e-5)
                checks.append(dict(model=stem,selected_step=report['selected_step'],selected_lr=report['selected_lr'],
                                   test_nmse_recomputed=got['mean_nmse'],test_nmse_reported=report['test70_model']['mean_nmse'],
                                   nonlinear_homogeneity_deviation=nonlinear_ratio,
                                   checkpoint_sha256=m.sha(checkpoint),passed=True))
    result=dict(device='cpu',n_checks=len(checks),checks=checks,passed=len(checks)==12)
    output='checkpoint_audit_partial.json' if a.available else 'checkpoint_audit.json'
    (HERE/output).write_text(json.dumps(result,indent=2)+'\n')
    print(f'Validated {len(checks)}/12 retrieved checkpoints, validation choices, and recomputed held-out errors.')


if __name__=='__main__':main()
