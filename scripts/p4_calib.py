"""P4: clean firing-rate statistics (r*, sigma*) for ThreshAdaptSNNv2 on the DR nets -- exactly the
procedure of scripts/p2_freeze_snn_v2.py --calib (512 decisions of data/t2/round9.npz clean
observations, RNG seed 12345, sigma-delta events per episode), written next to each checkpoint
as <ckpt>_calib.npz. Verifies first that the procedure reproduces the archived SNN v2 calib files.
  python scripts/p4_calib.py assets/snn_v2_dr/snn_v2_dr_seed0.pt ..."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def stats_for(ckpt, F, sel):
    import torch
    from nmc.controllers.snn_v2 import load_snn_v2
    net, ck = load_snn_v2(ckpt)
    assert ck["events"] == "sd:theta=0.01,nmax=3,leak=1.0"
    T = ck["tsteps"]
    x = torch.as_tensor(np.repeat(F[sel][None], T, axis=0))
    with torch.no_grad():
        _, spikes = net(x)
    out = {}
    for l in range(len(net.lif)):
        cnt = torch.stack([s[l] for s in spikes]).sum(0).numpy() / T
        out[f"r_star_L{l}"] = cnt.mean(0)
        out[f"sigma_L{l}"] = cnt.std(0)
    out["n_obs"] = len(sel)
    out["source"] = "data/t2/round9.npz clean observations, seed 12345"
    return out


def main():
    import torch
    from nmc.controllers.snn_v2 import calib_path, snn_v2_path
    from nmc.encoding.lidar_events import encode_episode
    from nmc.encoding.spike_encoding import encode_nav_obs_direct
    torch.set_num_threads(4)
    z = np.load(ROOT / "data" / "t2" / "round9.npz")
    obs, ep = z["obs"], z["ep"]
    feats = []
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        X = obs[idx].astype(np.float64)
        evc = encode_episode(X, "sd:theta=0.01,nmax=3,leak=1.0")
        d = np.stack([encode_nav_obs_direct(o, 1)[0] for o in X])
        feats.append(np.concatenate([d, evc], 1))
    F = np.concatenate(feats).astype(np.float32)
    sel = np.random.default_rng(12345).choice(len(F), size=min(512, len(F)), replace=False)
    ref = stats_for(snn_v2_path(0), F, sel)
    old = np.load(calib_path(snn_v2_path(0)))
    same = all(np.array_equal(ref[k], old[k]) for k in ("r_star_L0", "sigma_L0", "r_star_L1", "sigma_L1"))
    print("reproduces archived SNN v2 seed 0 calib:", same)
    if not same:
        raise SystemExit("calibration procedure does not reproduce the archived file")
    for c in sys.argv[1:]:
        p = ROOT / c
        out = stats_for(p, F, sel)
        dst = calib_path(p)
        if dst.exists():
            print("exists, skip", dst); continue
        np.savez(dst, **out)
        print(f"{c}: r* L0 {out['r_star_L0'].mean():.4f} L1 {out['r_star_L1'].mean():.4f} -> {dst.name}")


if __name__ == "__main__":
    main()
