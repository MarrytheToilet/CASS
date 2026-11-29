"""Execute the user's authorized AutoDL shutdown after local evidence checks."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ARCHIVE=Path('/home/hanyu/research/CASS-artifacts/2026-10-09')
HOST='root@connect.bjb1.seetacloud.com'
SSH=['ssh','-p','20886','-o','BatchMode=yes','-o','ConnectTimeout=10',
     '-o','ProxyCommand=nc -X connect -x 127.0.0.1:7897 %h %p',HOST]
REMOTE_PYTHON='/root/autodl-tmp/CASS-rebuttal-20260927/.venv/bin/python'


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true',required=True);ap.parse_args()
    archive=json.loads((ARCHIVE/'archive_verification.json').read_text())
    checkpoints=json.loads((HERE/'checkpoint_audit.json').read_text())
    drafts=json.loads((ROOT/'rebuttal/kdd2027-cycle1/validation.json').read_text())
    assert archive['passed'] and archive['full_rehash'] and archive['verified_files']==392
    assert checkpoints['passed'] and checkpoints['n_checks']==12
    assert drafts['passed']
    probe=subprocess.run(SSH+['nvidia-smi --query-compute-apps=pid --format=csv,noheader'],capture_output=True,text=True,timeout=25)
    assert probe.returncode==0 and not probe.stdout.strip(), 'GPU work remains or preflight failed'
    receipt=dict(authorization='User requested completion and shutdown before 08:00 Beijing; physical GPUs 0/1 only.',
                 requested_utc=now(),archive_manifest_sha256=archive['manifest_sha256'],
                 checkpoint_audit_sha256=hashlib.sha256((HERE/'checkpoint_audit.json').read_bytes()).hexdigest(),
                 gpu_processes_before_shutdown=[],verification=[])
    program='''import subprocess,json,hashlib
print(json.dumps({'shutdown_request_started':True}),flush=True)
r=subprocess.run(['/bin/bash','/usr/bin/shutdown'],capture_output=True,text=True)
out={'shutdown_returncode':r.returncode,'stdout_sha256':hashlib.sha256(r.stdout.encode()).hexdigest(),'stderr_sha256':hashlib.sha256(r.stderr.encode()).hexdigest(),'stdout_bytes':len(r.stdout),'stderr_bytes':len(r.stderr)}
try:
 d=json.loads(r.stdout)
 if isinstance(d,dict):out['response_flags']={k:v for k,v in d.items() if k.lower() in ['code','status','success'] and isinstance(v,(int,float,bool,type(None)))}
except ValueError:pass
print(json.dumps(out),flush=True)
'''
    try:
        r=subprocess.run(SSH+[REMOTE_PYTHON+' -'],input=program,capture_output=True,text=True,timeout=45)
        receipt['ssh_returncode']=r.returncode
        receipt['acknowledgements']=[]
        for line in r.stdout.splitlines():
            try:receipt['acknowledgements'].append(json.loads(line))
            except ValueError:pass
    except subprocess.TimeoutExpired:
        receipt['ssh_timeout']=True
    path=ARCHIVE/'shutdown_receipt.json'
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    failures=0
    for _ in range(8):
        time.sleep(10)
        try:
            r=subprocess.run(SSH+['true'],capture_output=True,text=True,timeout=20)
            available=r.returncode==0
        except subprocess.TimeoutExpired:available=False
        failures=0 if available else failures+1
        receipt['verification'].append(dict(utc=now(),ssh_available=available))
        path.write_text(json.dumps(receipt,indent=2)+'\n')
        if failures>=3:break
    receipt['ssh_unavailable_confirmed']=failures>=3
    receipt['finished_utc']=now()
    path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2),flush=True)
    assert receipt['ssh_unavailable_confirmed'], 'Instance still reachable; inspect official shutdown response'


if __name__=='__main__':main()
