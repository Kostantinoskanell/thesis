"""P4 sanity: closed-loop success of DR / ceiling / SNN v2 nets on the SNN v2 evaluation protocol
(150 faulted seeds 30000-30149, one sampled fault per seed, p_none 0.2; scripts/t2_eval_students.run,
imported unchanged) -> archive/P4_dr_ceiling/sanity/eval_faults.csv (resumable).
  python scripts/p4_sanity_eval.py --nets assets/snn_v2/snn_v2_seed0.pt,... --workers 4"""
import argparse, csv, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from t2_eval_students import run, FIELDS  # noqa: E402

OUT = ROOT / "archive" / "P4_dr_ceiling" / "sanity" / "eval_faults.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", required=True)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT) as fh:
            done = {(r["student"], int(r["seed"])) for r in csv.DictReader(fh)}
    specs = ["snn:" + n for n in a.nets.split(",")]
    for s in specs:
        assert (ROOT / s[4:]).exists(), s
    tasks = [(s, 30000 + i) for i in range(a.episodes) for s in specs if (s, 30000 + i) not in done]
    print(f"{len(done)} done, {len(tasks)} to run", flush=True)
    new = not OUT.exists()
    t0 = time.time()
    with open(OUT, "a", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        futs = [ex.submit(run, s, sd) for s, sd in tasks]
        for i, fu in enumerate(as_completed(futs)):
            w.writerow(fu.result()); fh.flush()
            if (i + 1) % 50 == 0:
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
