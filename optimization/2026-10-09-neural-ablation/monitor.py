"""Read-only SSH progress polling and automatic retrieval of final result ledgers."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import time
import tarfile

HERE = Path(__file__).resolve().parent
REMOTE = "/root/autodl-tmp/CASS-neural-20261009/optimization/2026-10-09-neural-ablation"
PYTHON = "/root/autodl-tmp/CASS-rebuttal-20260927/.venv/bin/python"
HOST = "root@connect.bjb1.seetacloud.com"
OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o",
           "ProxyCommand=nc -X connect -x 127.0.0.1:7897 %h %p"]


def remote(code):
    proc = subprocess.run(["ssh","-p","20886",*OPTIONS,HOST,PYTHON+" -"],
                          input=code,text=True,capture_output=True,timeout=45)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip()[-1000:])
    return json.loads(proc.stdout)


def poll():
    code = f'''from pathlib import Path
import json
p=Path({REMOTE!r})
s=json.loads((p/'run_state.json').read_text())
tails={{}}
for name in ['controller.log','fit_0.log','fit_1.log','evaluate_0.log','evaluate_1.log']:
 f=p/name
 if f.exists():tails[name]=f.read_text().splitlines()[-4:]
print(json.dumps({{'state':s,'log_tails':tails}}))
'''
    result = remote(code)
    result["retrieved_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (HERE/"remote_status.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def retrieve():
    code = f'''from pathlib import Path
import tarfile,json,hashlib
p=Path({REMOTE!r}); archive=p/'reports.tar.gz'
files=[f for f in p.iterdir() if f.is_file() and f.suffix in ['.json','.jsonl','.log','.py','.md']]
with tarfile.open(archive,'w:gz') as tar:
 for f in files:tar.add(f,arcname=f.name)
print(json.dumps({{'path':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'files':len(files)}}))
'''
    receipt = remote(code)
    archive = HERE/"remote_reports.tar.gz"
    subprocess.run(["scp","-P","20886",*OPTIONS,HOST+":"+receipt["path"],str(archive)],
                   check=True,timeout=120)
    import hashlib
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt["sha256"]
    out = HERE/"remote_results"
    out.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        assert all(Path(m.name).name==m.name and m.isfile() for m in tar.getmembers())
        tar.extractall(out, filter="data")
    (HERE/"retrieval_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--once",action="store_true")
    args=p.parse_args()
    deadline=time.monotonic()+6.25*3600
    while time.monotonic()<deadline:
        try:
            status=poll()
            state=status['state']
            print(status['retrieved_utc'],state['status'],flush=True)
            if args.once:
                print(json.dumps(status['log_tails'],indent=2),flush=True)
                return
            if state['status'] in ['complete','failed']:
                retrieve()
                return
        except Exception as exc:
            print(type(exc).__name__,str(exc),flush=True)
            if args.once:raise
        time.sleep(90)
    raise TimeoutError('Monitoring window ended; remote controller retains its own time limit.')


if __name__=='__main__':main()
