"""Mine Llama null-contrast activations at layers 12/14/16 (dictionary + novel + compound
tasks, for layer ablations and novel/compound oracles) and test-time signatures for
k in {1,2,4,8}. Optionally compare layers 12/16 with the original cached run."""
import argparse
import json
import time
import torch
from v2lib import NEW, NIGHT, ALL_TASKS, NOVEL, COMPOUND, SEEDS, get_task, demos, extract_k, mine_null
from cass.models import HookedLM

LAYERS = [12, 14, 16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-archive', action='store_true',
                        help='Compare against the September tensor archive and update mine_checks.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    hlm = HookedLM('llama31-8b')
    folder = NEW / 'llama_null3'
    folder.mkdir(exist_ok=True)
    sig = NEW / 'sig'
    sig.mkdir(exist_ok=True)
    checks = dict(null={}, signature={})
    t0 = time.time()
    for name in ALL_TASKS + NOVEL + COMPOUND:
        path = folder / f'{name}.pt'
        if not path.exists():
            torch.save(mine_null(hlm, get_task(name), LAYERS), path)
        if args.check_archive and name in ALL_TASKS:
            new = torch.load(path, weights_only=True)
            old = torch.load(NIGHT / 'llama_null_activations' / f'{name}.pt', weights_only=True)
            checks['null'][name] = {l: float((new['G_by_layer'][l].float() - old['G_by_layer'][l].float()).abs().max())
                                    for l in [12, 16]}
        print('null', name, round(time.time() - t0), flush=True)
    for name in ALL_TASKS + NOVEL + COMPOUND:
        task = get_task(name)
        for seed in SEEDS:
            for k in [4, 1, 2, 8]:
                path = sig / f'k{k}_{name}_{seed}.pt'
                if not path.exists():
                    torch.save(extract_k(hlm, demos(task, seed, k), LAYERS if k == 4 else [12, 16], seed), path)
                if args.check_archive and k == 4:
                    new = torch.load(path, weights_only=True)
                    old = torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
                    checks['signature'][f'{name}_{seed}'] = {l: float((new['null'][l] - old['null'][l]).abs().max() / old['null'][l].abs().max())
                                                            for l in [12, 16]}
        print('sig', name, round(time.time() - t0), flush=True)
    if args.check_archive:
        (NEW / 'mine_checks.json').write_text(json.dumps(checks, indent=1) + '\n')
    (NEW / 'mine_done.json').write_text('{"complete":true}\n')


if __name__ == '__main__':
    main()
