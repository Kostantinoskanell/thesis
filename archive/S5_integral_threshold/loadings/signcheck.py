import sys, numpy as np, torch
sys.path.insert(0,'src'); sys.path.insert(0,'scripts')
from s5_runner import _record
from nmc.controllers.snn_v2 import load_snn_v2, snn_v2_path
from nmc.controllers.thresh_integral import loading_path
out = []
for net in (0, 1, 2):
    _, X, _ = _record(net, [4180], 2)
    z = np.load(loading_path(snn_v2_path(net)))
    netw, _ = load_snn_v2(snn_v2_path(net))
    x = torch.as_tensor(X).permute(1, 0, 2).contiguous()
    for a in (-0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5):
        for l in (0, 1):
            netw.lif[l].v_th = torch.as_tensor(1.0 + a * z[f"k_L{l}"], dtype=torch.float32)
        with torch.no_grad():
            o, _ = netw(x)
        act = o.view(o.shape[0], netw.n_pops, netw.pop_size).sum(-1).argmax(-1).numpy()
        print(f"net{net} I=a*k a={a:+.3f}: fwd {np.mean(act==0):.2f} left {np.mean(act==1):.2f} right {np.mean(act==2):.2f} other {np.mean(act==3):.2f}", flush=True)
