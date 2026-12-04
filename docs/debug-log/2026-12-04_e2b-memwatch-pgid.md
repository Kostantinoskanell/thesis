# 2026-12-04 — E2b: memory watcher watched the wrong process group (and a `pkill -f` killed its own shell)

**Symptom.** After launching `scripts/e2b_runner.py` (5 workers) with `setsid nohup`, the E2b memory watcher
(`archive/E2b_body_shifts/logs/memwatch.sh`) logged `e2b_rss_MB=11` although the workers held ~4.6 GB.
The first attempt to restart the watcher used `pkill -u $USER -f "logs/memwatch.sh 568925"`; it exited with
code 144 because the pattern also matched the invoking bash command line, i.e. it killed its own shell.

**Cause.** (1) `pgrep -f "e2b_runner.py ..." | head -1` returned the `setsid`/wrapper PID (568925), not the
Python parent; the real process group was 568931. (2) `ps -o rss= -g PG` selects by *session/group name*,
not by process-group id, so it summed nothing. (3) `pkill -f` matches full command lines, including the
shell that runs it — the reason the weekend rules forbid it.

**Fix.** Read the PGID from `ps -o pgid=` of a worker; sum RSS with `ps -eo pgid=,rss= | awk '$1==PG'`;
kill only that group (`kill -- -PG`). The run itself was never affected (no worker was touched; 3840/3840
tasks completed, peak RSS 5.1 GB, `logs/mem.log`).

**Lesson.** Never use `pkill -f`; record the PGID explicitly at launch (`logs/main.pgid`) and verify the
watcher's first reading against `free`/`ps` before relying on it.
