"""Bounded, resumable controller. Uses only the newly authorized physical 0/1."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPT = HERE / "experiment.py"
STATE = HERE / "run_state.json"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(state):
    state["updated_utc"] = now()
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(STATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=6.)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()
    # Prevent accidentally starting a second controller in the same run directory.
    import fcntl
    lock = (HERE/"controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device_text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used", "--format=csv,noheader,nounits"], text=True)
    devices = {int(v[0]):v for line in device_text.splitlines() if (v:=[x.strip() for x in line.split(',')])}
    assert all(i in devices for i in [0,1]), "The authorized physical devices must exist"
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    for gpu in [0,1]:
        assert devices[gpu][1] not in processes, f"GPU {gpu} has an existing compute process"
        assert int(devices[gpu][3]) < 2048, f"GPU {gpu} is not sufficiently idle"
    codefiles = [SCRIPT, Path(__file__)] + sorted((ROOT/"src/cass").glob("*.py"))
    state = dict(status="starting", started_utc=now(), pid=os.getpid(),
                 physical_gpus=[0,1], devices=devices, max_hours=args.max_hours,
                 steps=args.steps, python=sys.executable, stages=[],
                 code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in codefiles})
    if STATE.exists():
        (HERE/f"run_state_previous_{time.time_ns()}.json").write_bytes(STATE.read_bytes())
    save(state)
    deadline = time.monotonic()+args.max_hours*3600
    children = []
    env = os.environ.copy()
    env.update(CASS_MODELS_DIR=str(ROOT/"models"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")

    def run_stage(name, jobs):
        state["status"] = name
        entry = dict(name=name, started_utc=now(), jobs=[])
        state["stages"].append(entry)
        children.clear()
        for gpu, arguments in jobs:
            child_env = env.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
            logfile = HERE/f"{name}_{gpu if gpu is not None else 'cpu'}.log"
            log = logfile.open("a")
            command = [sys.executable,str(SCRIPT),*arguments]
            proc = subprocess.Popen(command,env=child_env,stdout=log,stderr=log,
                                    stdin=subprocess.DEVNULL,cwd=ROOT,start_new_session=True)
            log.close()
            children.append(proc)
            entry["jobs"].append(dict(gpu=gpu,pid=proc.pid,arguments=arguments,log=logfile.name))
        save(state)
        while True:
            codes = [c.poll() for c in children]
            for job, code in zip(entry["jobs"], codes): job["returncode"] = code
            save(state)
            if any(code not in [None,0] for code in codes):
                raise RuntimeError(f"{name} failed with {codes}; inspect its logs")
            if all(code == 0 for code in codes): break
            if time.monotonic() > deadline: raise TimeoutError("Run time limit reached")
            time.sleep(5)
        entry["finished_utc"] = now()
        save(state)

    try:
        run_stage("selftest", [(None,["selftest"])])
        run_stage("prepare", [(None,["prepare"])])
        run_stage("fit", [(0,["fit","--kind","linear","--steps",str(args.steps)]),
                           (1,["fit","--kind","nonlinear","--steps",str(args.steps)])])
        run_stage("evaluate", [(0,["evaluate","--seeds","0,2"]),
                                (1,["evaluate","--seeds","1"])])
        run_stage("summarize", [(None,["summarize"])])
        state["status"]="complete"
        state["finished_utc"]=now()
        save(state)
    except BaseException as exc:
        # Only terminate processes created by this controller, never other jobs.
        for child in children:
            if child.poll() is None: os.killpg(child.pid,signal.SIGTERM)
        for child in children:
            try: child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        state.update(status="failed",error=str(exc),finished_utc=now())
        save(state)
        raise


if __name__=="__main__": main()
