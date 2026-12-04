# 2026-12-04: M12p mover-world DAgger does not raise imitation fidelity (val accuracy misleads); session pause mid-track

**Track:** M12p (`archive/M12p_motion_input/`).

## Symptom

1. Best-val accuracy *fell* every DAgger round in both arms (r0 → r2: 0.76–0.77 → 0.73–0.75), which looks like
   forgetting.
2. Closed loop, the motion-aware net, the same-recipe control and Frozen SNN v2 are indistinguishable. Screening
   pooled moving collisions: 40.7 / 40.1 / 40.6 %. Evaluation: |Δ| ≤ 2.4 pts everywhere.
3. The session stopped at about 08:38 (usage limit) and resumed at 11:00. No process was running at the resume.

## Cause

1. The validation set is not fixed across rounds. `--val-base-rounds` adds 10 % of each new on-policy round, and
   those episodes are student-driven failures, so the falling numbers measure a harder validation set, not
   forgetting.
2. A fair offline check (exploratory, `analysis/offline_teacher_agreement.txt`) evaluated each seed's nets on
   other seeds' on-policy rounds, which none of them trained on. T1 agreement is **59–60 % for all three nets**
   (Frozen ≥ control ≈ motion in every condition). The 2 × 200 on-policy episodes plus the 600 teacher episodes
   are about 35 % of the training set, trained for 4 epochs at 2e-4. That recipe barely moves the policy: 77–88 %
   of closed-loop episode outcomes are identical to Frozen's, and rescues ≈ losses.
   * The trace pathway *is* used. Its layer-1 current is larger than the fast-event current, and zeroing it
     changes 9–12 % of decisions.
   * So the bottleneck is how well the student fits T1's (often nearly tied) soft labels. The missing input is
     not the limit.
3. The pause was the usage limit, not a crash. Screening had finished at 08:37 (8,100 / 8,100 rows, no
   duplicates). Nothing had to be re-run: choice.json was written at 11:02 and the evaluation launched at
   11:02.

## Fix / what was done

* Nothing was changed post hoc. The pre-registered stop rule fired (motion not below control), and the evaluation
  ran at 20 seeds as planned.
* The offline-agreement and trace-usage diagnostics are labelled exploratory.

## Lesson

* Do not read best-val accuracy across DAgger rounds when the validation set grows with on-policy data. Use a
  fixed, unseen on-policy set for every net.
* Check offline teacher agreement on unseen mover data *before* a closed-loop evaluation. If the student cannot
  fit the teacher better than Frozen offline, a new input cannot show up closed loop.
