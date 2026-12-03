"""L9c: scripts/l9_render.py with a per-panel variant (incl. the write-verify token 'devwv:...').

Spec format: --spec 'label=path|variant', e.g. --spec 'k0=data/l9_final/t2c_sp_s0.pt|devwv:L32 s2 d5 k0@0'.
Everything else (episode, camera, labels, GIF + strip) is l9_render.py's, unchanged; leave --variant empty.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import l9_walktest  # noqa: E402

_orig = l9_walktest.build_policy


def build_policy(name, path, variant=None):
    v = ""
    if "|" in path:
        path, v = path.split("|", 1)
    pol, cb = _orig(name, path, variant)
    if v:
        from l9c_device import apply_l9c_variant
        pol, cb = apply_l9c_variant(pol, v)
        pol.name = f"{name}"
    return pol, cb


l9_walktest.build_policy = build_policy

if __name__ == "__main__":
    import l9_render
    l9_render.main()
