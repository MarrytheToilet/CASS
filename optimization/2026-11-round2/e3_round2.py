"""E3 unified recipe (../2026-11-v2/e3_models.py, unchanged) for additional models.

Only differences: extra model keys registered in cass.config.MODEL_PATHS and all outputs
(<model>_null/, <model>_sig/, <model>_layer_scan.json, <model>_v2.jsonl) written to this folder.
Usage: python e3_round2.py qwen3-8b | llama32-3b-it
"""
import r2lib  # noqa: F401  (must precede e3_models import: redirects NEW)
import e3_models

assert e3_models.NEW == r2lib.HERE

if __name__ == '__main__':
    e3_models.main()
