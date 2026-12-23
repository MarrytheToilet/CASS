"""Round-2 helpers: re-use the frozen 2026-11-v2 code, redirect all outputs here."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / '2026-11-v2'
sys.path.insert(0, str(V2))
import v2lib  # noqa: E402

v2lib.NEW = HERE  # Ledger writes <stem>.jsonl into this folder

from cass.config import MODEL_PATHS  # noqa: E402

EXTRA_MODELS = {key: MODEL_PATHS[key] for key in ('qwen3-8b', 'llama32-3b-it')}
