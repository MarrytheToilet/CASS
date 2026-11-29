"""User-authorized hard stop before 08:00 Beijing; no file deletion."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
DEADLINE = dt.datetime.fromisoformat('2026-10-09T07:58:00+08:00')

while True:
    now = dt.datetime.now(dt.timezone.utc)
    state = dict(deadline=DEADLINE.isoformat(), observed_utc=now.isoformat(),
                 purpose='Explicit user deadline: finish and shut down before 08:00 Beijing')
    (HERE/'deadline_guard_state.json').write_text(json.dumps(state, indent=2)+'\n')
    if now >= DEADLINE:
        print('User-authorized deadline reached; stopping AutoDL instance.', flush=True)
        result = subprocess.run(['/usr/bin/shutdown'], capture_output=True, text=True)
        (HERE/'deadline_shutdown_result.json').write_text(json.dumps(dict(
            returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), indent=2)+'\n')
        if result.returncode == 0:
            break
    time.sleep(30)
