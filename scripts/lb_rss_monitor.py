"""L-B: log the total RSS of the L-B process trees every 30 s (roots: processes whose command line
contains lb_ scripts or the L-B DR trainer); prints the running peak. Run in background; kill by PID."""
import os, sys, time
OUT = sys.argv[1]
KEYS = ("lb_run.py", "lb_dr_train.sh", "lb_collect_dr.py", "lb_render.py", "lb_screen_rules.sh", "lb_eval.sh", "lb_dr_train", "lb_dr_queue")
me = os.getpid()
peak = 0
while True:
    procs = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            st = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
            rss = int(open(f"/proc/{p}/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            procs[int(p)] = (int(st[1]), cmd, rss)
        except Exception:
            continue
    roots = {p for p, (pp, cmd, _) in procs.items() if any(k in cmd for k in KEYS) and p != me}
    tot, members = 0, set()
    for p in procs:
        q, seen = p, 0
        while q in procs and seen < 50:
            if q in roots:
                members.add(p); break
            q = procs[q][0]; seen += 1
    tot = sum(procs[p][2] for p in members)
    peak = max(peak, tot)
    with open(OUT, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} rss_mb {tot/2**20:.0f} peak_mb {peak/2**20:.0f} nproc {len(members)}\n")
    time.sleep(30)
