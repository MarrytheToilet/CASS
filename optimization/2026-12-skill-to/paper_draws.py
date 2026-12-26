"""Frozen single-task runner on all 45 targets. Archive each draw separately."""

import sys
import chain_confirm as trial

if __name__ == "__main__":
    for value in sys.argv[1:]:
        trial.SEED = int(value)
        trial.DEST = trial.HERE / f"paper_{value}.jsonl"
        trial.run()
    print("ALL_FINISHED")
