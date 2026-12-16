"""I8: write PLAN.sha256 (first line = PLAN.md; then every file the evaluation depends on). Run once, before eval.
Refuses to overwrite an existing lock."""
import hashlib
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "I8_observable_velocity_mpc"
FILES = ["archive/I8_observable_velocity_mpc/PLAN.md", "archive/I8_observable_velocity_mpc/tracker_params.json",
         "archive/I8_observable_velocity_mpc/seed_scan.json",
         "src/nmc/controllers/scan_tracker.py", "src/nmc/controllers/observable_mpc.py",
         "scripts/i8_runner.py", "scripts/i8_analysis.py", "scripts/i8_tune.py", "scripts/i8_gifs.py",
         "scripts/i8_seed_scan.py", "scripts/i8_checks.py",
         "scripts/av_runner.py", "scripts/e4_runner.py", "scripts/p2_runner.py", "scripts/p2_shifts.py",
         "scripts/bl_runner.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/controllers/mpc_teacher.py",
         "src/nmc/controllers/mpc_variants.py", "src/nmc/controllers/looming_reflex.py",
         "src/nmc/controllers/snn_v2.py", "archive/T1_teacher_v2/sysid.json"]
p = OUT / "PLAN.sha256"
if p.exists():
    raise SystemExit("PLAN.sha256 exists: the plan is already locked (use the Amendments section)")
lines = [f"{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}" for f in FILES]
lines.append(f"# locked {time.strftime('%Y-%m-%dT%H:%M:%S%z')} (sha256 of the bytes on disk, Windows checkout)")
p.write_bytes(("\n".join(lines) + "\n").encode())
print("\n".join(lines))
