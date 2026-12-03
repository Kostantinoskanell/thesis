# 2026-12-03 — E7: pre-registered "rule > DR-frozen" passes, but against a control degraded by the hold-out, and the gain is reward-free

**Symptom.** E7 (`archive/E7_heldout_family/`): the meta-learned ABCD rule on the 3-family DR nets beats those nets frozen
on the held-out family (steer_bias) by +3.4 pts, Holm p 6e-6 — the R4 E7 criterion is formally met.

**Cause (what the extra arms show).**
1. The 3-family DR-frozen control is itself **worse than plain SNN v2** on the held-out family (−5.9 pts, all static
   collisions); P4's DR net that *saw* steer_bias is ≡ Frozen. Training on latency / yaw / trap data without steer_bias
   costs steer_bias robustness, so "> DR-frozen" is a bar below the baseline. The rule stays −2.5 below Frozen.
2. The pre-registered conditional mechanism control (temporally shuffled reward in the modulator) keeps the whole gain
   (−0.2, TOST ≡) and the gain is present in episode 1 → not reward-modulated learning. Meta-ES had shrunk η (×10^-1.6
   input layer) and raised the anchor: drift ≈ 1 % of ‖W0‖.
3. DR3 nets are not broken: ≡ Frozen and ≡ DR4 with no shift and on cmd_latency (`analysis/sanity.md`) → specific negative transfer.

**Fix.** None needed in code. Reported verdict: criterion met, substantive H1 not supported (README TL;DR).

**Lesson.** A criterion "plastic > DR-frozen" must be read together with "DR-frozen vs Frozen" and a mechanism control;
held-out DR can be *negative* transfer. Pre-register the shuffle control as conditional on a pass (done here) — it was decisive.
