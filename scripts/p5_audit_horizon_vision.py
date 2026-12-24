"""P5 audit (24 Dec 2026): 10 s runs of S* vs the P5 retrained walker, ideal float weights, with and without terrain vision.

Run from the repo root with PYTHONPATH="src;scripts": python scripts/p5_audit_horizon_vision.py <out.json>
"""
import sys,itertools,collections,time,json
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
CK={'S*':'assets/t1_terrain/t1s_final/S_star_g1none_it150.pt','memaware':'data/p5_memristor/sstar_memaware_L16_s0.pt'}
T='assets/t1_terrain/t1s_final/tiles_5001.npz'
def job(a):
    torch.set_num_threads(1)
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim,build_model,load_tiles
    from nmc.locomotion.terrain_students import load_student
    ck,vis,cell,ep=a; tiles=load_tiles(T); pol=load_student(CK[ck]); rng=np.random.default_rng(555000+ep)
    dx,dy,yaw=rng.uniform(-.25,.25),rng.uniform(-.25,.25),rng.uniform(-.2,.2)
    ft=tiles['flat']; fs=Go2TerrainSim(build_model(ft['h'],ft['x0'],ft['y0'],ft['res'])); fs.heading_target=0.; fs.reset((float(ft['center'][0]),float(ft['center'][1])),0.)
    flat=np.array(fs.obs()[48:235],copy=True)
    t=tiles[cell]; sim=Go2TerrainSim(build_model(t['h'],t['x0'],t['y0'],t['res'])); cx,cy=map(float,t['center'][:2]); sim.heading_target=0.; sim.reset((cx+dx,cy+dy),yaw)
    st=pol.zero_state(1,torch.device('cpu')); fall=0; enc=0.; n=0
    with torch.no_grad():
        for k in range(500):
            o=np.array(sim.obs(),dtype=np.float32,copy=True)
            if vis=='blind': o[48:235]=flat
            y,st,_a,_e,c=pol.net.step(pol.normalize(torch.from_numpy(o)[None]),st,record=True); enc+=float(c[0]); n+=1
            sim.step(y[0].numpy())
            if sim.base_contact() or sim.tilted(): fall=1; break
    return dict(ck=ck,vis=vis,cell=cell,ep=ep,fall=fall,prog=float(sim.d.qpos[0]-cx),enc=enc/(n*128))
if __name__=='__main__':
    z=np.load(T,allow_pickle=True); names=sorted({k.split('/')[0].split('__')[0] for k in z.files}); print(names[:60])
    from nmc.locomotion.terrain_mujoco import load_tiles
    av=list(load_tiles(T)); print(av)
    cells=[c for c in ('stairs_up_10','stairs_up_15','stairs_down_25','boxes_10') if c in av]
    J=list(itertools.product(CK,('see','blind'),cells,range(16))); t0=time.time()
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(job,J,chunksize=2))
    json.dump(R,open(sys.argv[1],'w')); g=collections.defaultdict(list); [g[(r['cell'],r['ck'],r['vis'])].append(r) for r in R]
    for k,v in sorted(g.items()): print(k,'fall %2d/16 prog %.2f cross2.5 %2d/16 enc %.3f'%(sum(r['fall'] for r in v),np.mean([r['prog'] for r in v]),sum((not r['fall']) and r['prog']>=2.5 for r in v),np.mean([r['enc'] for r in v])))
    print('sec',round(time.time()-t0))
