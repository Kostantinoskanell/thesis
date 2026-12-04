"""L9b: DAgger collection (scripts/l9_collect.py, unchanged) with the student deployed through an
L9 variant transform (scripts/l9_variants.py), e.g. memristive programming 'dev:L16 s2 d5@100'.
usage: l9b_collect_dev.py --variant 'dev:L16 s2 d5@100' <l9_collect.py args...>
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

i = sys.argv.index("--variant")
VARIANT = sys.argv[i + 1]
del sys.argv[i:i + 2]

import l9_collect  # noqa: E402
from l9_variants import apply_variant  # noqa: E402

_orig = l9_collect.load_policy


def _load(path, *a, **k):
    pol = _orig(path, *a, **k)
    pol._ckpt_path = path
    pol, _ = apply_variant(pol, VARIANT)
    print(f"student {path} deployed with variant {VARIANT!r}", flush=True)
    return pol


l9_collect.load_policy = _load
l9_collect.main()
