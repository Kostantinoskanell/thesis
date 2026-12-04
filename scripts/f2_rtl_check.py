"""F2 (optional) -- RTL check of the stochastic-rounding lane unit fpga/hdl/sr_lane.sv.

1. Dumps per-synapse vectors (w, anchor, dW, bound -> new w) for selected lanes from the Python
   golden engine (plasticity_engine.PlasticEngineInt, open-loop stress setting: recorded frames,
   matched eta, so many updates cross the int8 LSB) into archive/F2_plasticity_engine/rtl/.
2. If a Verilator binary is given (the pip wheel `verilator`, Apache-2.0 wrapper of upstream
   Verilator, installs without any licence/sign-in), builds tb_sr_lane.cpp + sr_lane.sv and
   replays the vectors: bit-exact = 0 mismatches.
3. If yowasp-yosys is given (pip, ISC), runs `synth_xilinx -family xc7` on sr_lane.sv and saves the
   cell statistics: an open-source synthesis estimate of ONE lane (LUT / FF / DSP48E1), not Vivado.

Tools live in a separate venv so the project venv is untouched, e.g.
    uv venv --python 3.11 /tmp/rtlvenv && uv pip install --python /tmp/rtlvenv/bin/python verilator yowasp-yosys
    python scripts/f2_rtl_check.py --verilator /tmp/rtlvenv/bin/verilator-cli --yosys /tmp/rtlvenv/bin/yowasp-yosys
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from nmc.fpga import plasticity_engine as pe
import f1_export_vectors as f1
import f2_export_vectors as f2

OUT = ROOT / "archive" / "F2_plasticity_engine" / "rtl"
HDL = ROOT / "fpga" / "hdl"


def dump(lanes, n_dec, net=0, preset="int8"):
    s = f2.SETS["ol"]
    p, m, eng = f2.make_engine(net, preset, s)
    frames = f1.make_frames(net, 1, p.cfg, p.theta)[:n_dec]
    from nmc.fpga import fixed_point as fx
    enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
    seeds = eng.ep.seeds.copy()
    rows = {L: [] for L in lanes}
    for n, fr in enumerate(frames):
        if fr[0]:
            enc.reset()
        ev = enc.step(fr[42:])
        xq = m.make_input(fr[1:42], ev)
        r = m.forward(xq, record=True)
        Lq = pe.lout_q16(0.5 * np.sin(0.7 * n), r["logits"], r["action"])
        W0, W2 = p.Wq[0].copy(), p.Wq[2].copy()
        eng.learn(r, xq, Lq, ta=True, ep=True)
        dW0, dW2 = eng.ep.last["dW0_sh"], eng.ep.last["dW2_sh"]
        for L in lanes:
            for (Wb, Wa, dW, A, wb) in ((W0, p.Wq[0], dW0, eng.ep.anchor_q[0], eng.ep.wb_q[0]),
                                        (W2, p.Wq[2], dW2, eng.ep.anchor_q[2], eng.ep.wb_q[2])):
                sl = np.s_[:, L::pe.LANES]
                assert np.abs(dW[sl]).max() < 2 ** 31
                rows[L].append(np.stack([Wb[sl].ravel(), A[sl].ravel(), dW[sl].ravel(),
                                         np.full(Wb[sl].size, wb), Wa[sl].ravel()], 1))
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for L in lanes:
        v = np.concatenate(rows[L])
        fn = OUT / f"sr_lane{L}_vectors.txt"
        with open(fn, "w") as f:
            f.write(f"{int(seeds[L])} {eng.ep.ANC} {(1 << (p.cfg.bits_of(0) - 1)) - 1} {len(v)}\n")
            np.savetxt(f, v, fmt="%d")
        changed = int((v[:, 0] != v[:, 4]).sum())
        print(f"lane {L}: {len(v)} vectors ({n_dec} decisions), {changed} weight changes -> {fn.name}")
        files.append(fn)
    return files, eng.ep.c.guard_bits, eng.ep.c.anchor_frac_bits


def run_verilator(vbin, files, G, ANCF, log):
    bdir = OUT / "obj_dir"
    if bdir.exists():
        shutil.rmtree(bdir)
    cmd = [vbin, "--cc", "--exe", "--build", "-j", "2", "-Wall", "-Wno-DECLFILENAME", "-Wno-UNUSEDSIGNAL",
           f"-GG={G}", f"-GANCF={ANCF}", "--Mdir", str(bdir), str(HDL / "sr_lane.sv"), str(HDL / "tb_sr_lane.cpp")]
    env = dict(os.environ, PATH=str(Path(vbin).resolve().parent) + os.pathsep + os.environ.get("PATH", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)   # verilated.mk calls `python`
    log.write("$ " + " ".join(cmd) + "\n" + r.stdout[-3000:] + r.stderr[-3000:] + "\n")
    if r.returncode:
        print(r.stderr[-3000:])
        return 1
    bad = 0
    for fn in files:
        r = subprocess.run([str(bdir / "Vsr_lane"), str(fn)], capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip())
        log.write(f"$ Vsr_lane {fn.name}\n{r.stdout}{r.stderr}\n")
        bad += r.returncode != 0
    shutil.rmtree(bdir)
    return bad


def run_yosys(ybin, G, ANCF, log):
    script = (f"read_verilog -sv {HDL / 'sr_lane.sv'}; chparam -set G {G} -set ANCF {ANCF} sr_lane; "
              "synth_xilinx -family xc7 -top sr_lane; stat")
    r = subprocess.run([ybin, "-q", "-p", script, "-l", str(OUT / "yosys_sr_lane_xc7.log")], capture_output=True,
                       text=True)
    log.write(f"$ yosys -p '{script}'\nreturncode {r.returncode}\n{r.stderr[-2000:]}\n")
    txt = (OUT / "yosys_sr_lane_xc7.log").read_text() if (OUT / "yosys_sr_lane_xc7.log").exists() else ""
    stat = txt[txt.rfind("Printing statistics"):] if "Printing statistics" in txt else r.stderr
    (OUT / "yosys_sr_lane_xc7_stat.txt").write_text(stat)
    print(stat[:3000])
    return r.returncode


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", default="0,9,15")
    ap.add_argument("--decisions", type=int, default=8)
    ap.add_argument("--verilator", default=None)
    ap.add_argument("--yosys", default=None)
    a = ap.parse_args()
    files, G, ANCF = dump([int(x) for x in a.lanes.split(",")], a.decisions)
    rc = 0
    with open(OUT / "rtl_check.log", "w") as log:
        if a.verilator:
            rc |= run_verilator(a.verilator, files, G, ANCF, log)
        else:
            print("no --verilator: vectors dumped only")
        if a.yosys:
            run_yosys(a.yosys, G, ANCF, log)
    print("RTL CHECK", "FAIL" if rc else "PASS")
    sys.exit(1 if rc else 0)
