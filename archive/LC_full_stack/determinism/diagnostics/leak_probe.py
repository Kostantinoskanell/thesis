import sys, os, gc, resource
sys.path.insert(0, "/home/ricky-stanicky/Bobot_Kanellos/thesis/scripts")
from lc_core import run_episode
def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**20
mode = sys.argv[1]; arm = sys.argv[2]
r0 = rss()
for i in range(30):
    run_episode(arm, 0, 14000 + i)
    if mode == "gc": gc.collect()
    if i % 10 == 9: print(mode, arm, i + 1, f"{rss():.0f} MB (start {r0:.0f})", flush=True)
