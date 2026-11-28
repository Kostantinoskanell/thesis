"""L9: quick per-command summary of a walk-test JSON (screening / progress use)."""
import collections, json, sys
import numpy as np
for path in sys.argv[1:]:
    for r in json.load(open(path)):
        g = collections.defaultdict(list)
        for e in r["episodes"]:
            g[e["tag"]].append(e)
        eps = r["episodes"]
        print(f"== {r['name']} {r.get('variant','')} shift={r.get('shift')} falls {sum(e['fell'] for e in eps)}/{len(eps)} "
              f"xy {np.nanmean([e['xy_err'] for e in eps]):.3f} wz {np.nanmean([e['wz_err'] for e in eps]):.3f} "
              f"rates {np.round(r.get('layer_rates', []), 3).tolist()}")
        for k, v in g.items():
            print(f"  {k:12s} falls {sum(e['fell'] for e in v)}/{len(v)} h {np.mean([e['height_mean'] for e in v]):.3f} "
                  f"xy {np.nanmean([e['xy_err'] for e in v]):.3f} wz {np.nanmean([e['wz_err'] for e in v]):.3f} "
                  f"v ({np.nanmean([e['vx_body'] for e in v]):+.2f},{np.nanmean([e['vy_body'] for e in v]):+.2f},{np.nanmean([e['wz_mean'] for e in v]):+.2f}) "
                  f"P {np.mean([e['mech_power_w'] for e in v]):.0f} CoT {np.mean([e['cot_mech'] for e in v]):.2f} "
                  f"jit {np.mean([e['action_jitter'] for e in v]):.3f} td {np.round(np.mean([e['touchdown_hz'] for e in v], 0), 1).tolist()}")
