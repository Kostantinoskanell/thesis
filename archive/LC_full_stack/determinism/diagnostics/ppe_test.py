import multiprocessing as mp, sys, os
from concurrent.futures import ProcessPoolExecutor, as_completed
def f(x): return x, os.getpid()
if __name__ == "__main__":
    ctx = sys.argv[1]
    with ProcessPoolExecutor(4, max_tasks_per_child=2, mp_context=mp.get_context(ctx)) as ex:
        futs=[ex.submit(f,i) for i in range(24)]
        r=[fu.result() for fu in as_completed(futs)]
    print(ctx, len(r), len({p for _,p in r}), "pids")
