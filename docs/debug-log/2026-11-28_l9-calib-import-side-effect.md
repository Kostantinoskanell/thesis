# 2026-11-28 — L9b: importing `scripts/l9_calib.py` runs a calibration on `sys.argv`

**Symptom.** `scripts/l9b_gate.py calib <ckpt>...` crashed with
`FileNotFoundError: ... 'calib'` before doing anything.

**Cause.** `scripts/l9_calib.py` has no `if __name__ == "__main__":` guard. Its calibration loop
`for ck in sys.argv[1:]` runs at import time. `l9b_gate.py` imported it (for the `Rec` class only),
so the loop ran on L9b's own argv and tried to load a checkpoint called `calib`.

**Damage.** None. The loop only writes `<ckpt>_l9calib.npz` when loading succeeds, and it refuses
to overwrite, so no file was written or changed (checked: no new `*_l9calib.npz`, and L9's three
calibration files are unchanged).

**Fix.** Removed the import from `l9b_gate.py`; it records its own signals. `l9_calib.py` is
left unchanged (L9 file, hashed in L9's pre-registration).

**Lesson.** Before importing an L9 script, check that it has a `__main__` guard. Of the L9 scripts
imported by L9b, `l9_walktest`, `l9_distill`, `l9_collect`, `l9_variants`, `l9_stats`, `l9_energy`
and `l9_analysis` are guarded or definition-only; `l9_calib` is not.
