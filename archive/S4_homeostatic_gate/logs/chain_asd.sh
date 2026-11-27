#!/bin/bash
# S4' second lane (2 workers): Track B reference verification, then the encoder evaluation.
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
. .venv/bin/activate
export OMP_NUM_THREADS=1
B=archive/S4_homeostatic_gate/bitcheck
python scripts/s4_bitcheck.py run --arm "Frozen SNNv2" --shift trap --severity 115 --net 0 --seed 31000 --eps 30 --out $B/verify_trackB_frozen_e1_n0_s31000.json &
python scripts/s4_bitcheck.py run --arm "ThreshAdapt SNNv2" --params '{"eta": 0.0009765625}' --shift trap --severity 11 --net 1 --seed 31005 --eps 30 --out $B/verify_trackB_ta_e1_n1_s31005.json &
wait
python - <<'PY'
import json, pandas as pd
d = pd.read_csv("archive/P4_dr_ceiling/ref_pc2/e1/episodes_e1.csv")
B = "archive/S4_homeostatic_gate/bitcheck"
out = []
for c, n, s, f in [("Frozen SNNv2", 0, 31000, "verify_trackB_frozen_e1_n0_s31000"),
                   ("ThreshAdapt SNNv2", 1, 31005, "verify_trackB_ta_e1_n1_s31005")]:
    x = d[(d.controller == c) & (d.net == n) & (d.seed == s)].sort_values("ep")
    mine = json.load(open(f"{B}/{f}.json"))
    same = sum(int(a["reached"]) == int(r.reached) and int(a["steps"]) == int(r.steps) and
               int(a["env_seed"]) == int(r.env_seed) and str(a["collision_kind"] or "") == ("" if pd.isna(r.collision_kind) else str(r.collision_kind))
               for a, r in zip(mine, x.itertuples()))
    out.append(f"{c} e1 net{n} seed{s}: {same}/{len(mine)} identical to Track B ref_pc2 rows ({len(x)} rows)")
open(f"{B}/verify_trackB.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
PY
python scripts/s4_runner.py --exp asd_sensor_bias,asd_lidar_yaw,asd_range_noise --workers 2
python scripts/s4_t2faults.py --arms "Frozen ASD SNNv2@a1,Frozen ASD SNNv2" --workers 2
echo CHAIN_ASD_DONE
