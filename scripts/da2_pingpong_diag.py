"""D-A2 exploratory diagnosis (screening unit net 0 seed 6000, first 400 decisions of episode 0; never an evaluation unit):
write rate and reversal fraction of the accumulate-then-write buffer on the input layer.
Run: python scripts/da2_pingpong_diag.py "<arm>" ["<arm>" ...]"""
import sys, numpy as np, torch
sys.path.insert(0,"scripts"); sys.path.insert(0,"src")
torch.set_num_threads(1)
import powered_retest as pr
for name in sys.argv[1:]:
    env=pr.Go2NavEnv(pr.env_cfg("sensor",0.2)); c=pr.build(name,0,6000)
    arr=c.arrays[0]; orig=arr._accumulate; st={"q":[],"fires":0,"rev":0,"n":0}
    last=np.zeros(arr.shape)
    def w(q):
        st["q"].append(np.abs(q).ravel()[::97].copy()); st["n"]+=1
        n=orig(q)
        if n is not None:
            f=n!=0; st["fires"]+=int(f.sum()); st["rev"]+=int((f&(np.sign(n)==-np.sign(last))&(last!=0)).sum())
            last[f]=n[f]
        return n
    arr._accumulate=w
    obs,_=env.reset(seed=600000); steps=0
    while True:
        a=c.act(obs); obs2,r,te,tr,info=env.step(a); c.observe(r,obs2,te or tr); obs=obs2; steps+=1
        if te or tr or steps>=400: break
    q=np.concatenate(st["q"])
    print(name, "decisions",st["n"],"fires/synapse/decision",st["fires"]/arr.acc.size/st["n"],
          "reversal frac",st["rev"]/max(st["fires"],1),"|q| median",np.median(q),"p99",np.percentile(q,99),"mean",q.mean())
    # anchor share
    print("  |W-W0|/step median", np.median(np.abs(c.layers[0].W-c.W0[0]))/(2*arr.Wr/15))
