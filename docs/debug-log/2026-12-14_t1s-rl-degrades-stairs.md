# 2026-12-14: T1-S S3. PPO fine-tuning degrades the spiking walker's stair skill; the encoder firing penalty was not switched off in RL

**Symptom.** All three S3 arms (from the G1 winner at it 150 to it 600; PLAN §8.3d) climb stairs *worse* than their
starting point. Quick screen, 16 episodes per cell, 0 falls everywhere:

| actor | stairs_up_10 | stairs_up_15 | flat / rough / slope |
|---|---|---|---|
| G1 winner, it 150 (start) | 1.00 | 0.56 | 1 / 1 / 1 |
| s3a, lr 1e-6 (pre-planned) | 0.88 | 0.12 | 1 / 1 / 1 |
| s3b, lr 1e-5 | 0.44 | 0.00 | 1 / 1 / 1 |
| s3c, lr 1e-5 + collision / air-time fix | 0.56 | 0.00 | 1 / 1 / 1 |

Stair failures are stalls or freezes, not falls.

**Two concurrent drifts after it 150** (training logs, `t1s/s3*_log.csv`):
1. **Scan-encoder firing decays.**
   * Values: 0.47 → 0.35 (s3a), 0.27 (s3b), 0.27 (s3c).
   * Cause: `t1s_tgrl.py` penalises `fire = hidden + encoder` with λ ramped to 0.3 by it 180. This is the same
     mechanism that killed S1's encoder in DAgger (PLAN §8.3b).
   * **The §8.3b decision (no encoder penalty) was not carried into the RL script. That is my oversight.**
   * The stair loss ranks with the encoder decay: s3a, the least decayed, lost the least.
2. **Drift away from the teacher without an imitation anchor.** Imitation MSE went 0.12 → 0.15 (s3a), 0.23 (s3b),
   0.22 (s3c), while the training terrain level stayed ≈ 5.7–6.0.

The design cannot separate the two. Both point the same way: the stock-reward PPO stage does not add stair skill to
the DAgger-distilled spiking walker, and here it removes some.

**Fix (not run tonight, recommended).** Re-run S3 with:
* `--enc-lam`-equivalent 0 in `t1s_tgrl.py` (penalise hidden firing only);
* the lagrange imitation anchor;
* the collision / air-time fix env.

**Selection consequence.** PLAN §8.3e: the final-evaluation spiking walker is chosen across all screened T1-S actors on
the screening seeds. The final evaluation uses fresh seeds.
