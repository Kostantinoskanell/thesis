"""M12f stage B: extra on-policy DAgger rounds = scripts/m12p_collect.py UNCHANGED (same mover-world training
distribution, pursuer excluded, clean observations, T1 labels, npz format), with M12f's fresh seed block:
env seed = 7,910,000 + 1000 * (rid - 1300) + i, rid 1301-1312 (rid = 1300 + 2 * (3 * inputidx + seed) + k) (seed_scan.json), written to data/m12p/ (the
trainer's data dir; names round13xx never collide with M12p's 12xx).

  python scripts/m12f_collect.py --rid 1311 --beta 0 --episodes 200 --student frozen:assets/m12f/A/sd_..._seed0.pt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m12p_collect as C  # noqa: E402

C.SEED0 = 7_910_000
C.RID0 = 1300

if __name__ == "__main__":
    rid = int(sys.argv[sys.argv.index("--rid") + 1])
    if not 1300 <= rid < 1330:
        raise SystemExit("M12f rids are 1300-1329")
    C.main()
