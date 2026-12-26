"""Verify the frozen remote file manifest against the local full archive."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[3] / Path('CASS-artifacts/2026-10-09')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true');args=ap.parse_args()
    manifest=json.loads((BASE/'archive_manifest.json').read_text())
    cachepath=BASE/'verification_cache.json'
    cache=json.loads(cachepath.read_text()) if cachepath.exists() and not args.full else {}
    verified=[];missing=[];mismatch=[];size=0
    for name,row in manifest['files'].items():
        p=BASE/'server'/name
        if not p.is_file():missing.append(name);continue
        stat=p.stat()
        if stat.st_size!=row['size']:mismatch.append(name);continue
        key=f'{stat.st_size}:{stat.st_mtime_ns}:{row["sha256"]}'
        if cache.get(name)!=key:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):h.update(block)
            if h.hexdigest()!=row['sha256']:mismatch.append(name);continue
            cache[name]=key
        verified.append(name);size+=row['size']
    links_ok=[]
    for name,target in manifest['symlinks'].items():
        p=BASE/'server'/name
        if p.is_symlink() and str(p.readlink())==target:links_ok.append(name)
        else:missing.append(name)
    cachepath.write_text(json.dumps(cache,indent=2)+'\n')
    out=dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),full_rehash=args.full,
             verified_files=len(verified),expected_files=len(manifest['files']),verified_bytes=size,
             total_bytes=sum(r['size'] for r in manifest['files'].values()),verified_symlinks=links_ok,
             missing=missing,mismatch=mismatch,passed=not missing and not mismatch,
             manifest_sha256=hashlib.sha256((BASE/'archive_manifest.json').read_bytes()).hexdigest())
    (BASE/'archive_verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['missing','mismatch','verified_symlinks']},indent=2))


if __name__=='__main__':main()
