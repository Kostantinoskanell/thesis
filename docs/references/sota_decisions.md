

## D32. Closing R4 phase 1 with DR-frozen and offline-retrain ceilings (PROPOSED — decided autonomously 2026-11-27 in W1 by Track B; verified by the lead; revisit)
* *Context.* The R4 "adapts" criterion needs Δ vs a DR-frozen net and the % of an offline-retrain ceiling;
  P3 had neither. Archived PC-1 rows are not bit-reproducible on PC 2.
* *Options.* (a) DR-frozen = SNN v2 recipe with a randomised shift distribution, labels from the nominal
  MPC; (b) the same with a shift-aware privileged teacher (bias-identified yaw model, latency-queue
  prefix); (c) domain randomisation with history input / recurrent memory (stronger, but a different
  architecture). Ceilings: (i) fresh training on the shift; (ii) warm start from SNN v2 + SNN-driven DAgger
  on the fixed shift. References: re-use PC-1 rows vs re-run on PC 2.
* *Choice.* (b) + (ii), references re-run on PC 2, DR distribution hash-locked before any data.
* *Why.* (b) keeps the SNN v2 architecture and recipe identical (the arm must differ from Frozen only in
  training data) while making the labels correct (nominal teacher 65% vs 95–100%); (ii) matches "what
  plasticity could ideally reach from the same net"; re-running references is the only valid pairing
  across platforms.
* *Fallback / revisit.* If a stronger DR control is wanted, (c) or more DR data, labelled exploratory. Revisit
  if a history-input navigator is adopted.
* *Outcome.* ThreshAdapt adapts under cmd_latency (+3.6 vs Frozen, +2.2 vs DR, 50% of the ceiling); not under
  steer_bias (harmful) or lidar_yaw (null). DR-frozen is a weak control (≤ +1.4 under E2/E3). E1 deficit is
  mostly OOD (trap ceiling +50), and ThreshAdapt's E1 gain is not reproduced by DR exposure (+8.3).
