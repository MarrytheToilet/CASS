"""Secondary analysis decided after seeing early development and first-split decisions."""

import math


def needs_search(info):
    losses = info["loss"]["mean/" + info["mode"]]
    if len(losses) != 4 or not all(math.isfinite(v) and v >= 0 for v in losses):
        raise ValueError("Expected four finite nonnegative held-out token losses")
    return sum(v < math.log(2) for v in losses) < 3


def guarded_path(info, path):
    return path if needs_search(info) else "adaptive"
