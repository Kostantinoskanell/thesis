"""M12p (archive/M12p_motion_input): motion-aware SNN v2 controller.

Additive module (nmc.controllers.snn_v2 is not edited). Importing it registers
    "Motion SNNv2" -> MotionSNNv2Controller
in nmc.controllers.snn_v2.CONTROLLERS, so scripts/e4_runner.build / build_controller can run it
with params {"_ckpt": <checkpoint>} exactly like the DR arm.

The network is the unchanged SNN v2 LIFNet (direct analog input + membrane readout, T = 5, state
reset per decision); only the input vector is longer: the checkpoint's "events" key is an
"sdtrace:..." spec (nmc.encoding.lidar_events_trace), which appends a slow synaptic trace of the
sigma-delta events (64 channels) after the 64 fast event channels. A plain SNNv2Controller refuses
such a checkpoint (unknown event mode), and a Motion controller on an "sd" checkpoint is identical
to SNNv2Controller (the dispatch falls back to the original encoder).
"""
from __future__ import annotations

import nmc.controllers.snn_v2 as _v2
from nmc.encoding.lidar_events_trace import make_encoder


class MotionSNNv2Controller(_v2.SNNv2Controller):
    """Frozen SNN v2 with the sdtrace event encoder (evaluation arm 'Motion SNNv2@M12p')."""

    def __init__(self, ckpt_path, seed: int = 0, device: str = "cpu"):
        orig = _v2.LidarEventEncoder
        _v2.LidarEventEncoder = make_encoder          # scoped: only this constructor call
        try:
            super().__init__(ckpt_path, seed=seed, device=device)
        finally:
            _v2.LidarEventEncoder = orig
        self.trace_nonzero = 0

    def _encode(self, obs):
        r = super()._encode(obs)
        if self.enc is not None and getattr(self.enc, "n_out", 64) == 128:
            self.trace_nonzero += int((r[0, 41 + 64:] > 1e-3).sum())
        return r

    def weight_norms(self) -> dict:
        nd = max(self.n_decisions, 1)
        return {"input_events_per_decision": self.input_events / nd,
                "trace_active_per_decision": self.trace_nonzero / nd}


_v2.CONTROLLERS.update({"Motion SNNv2": MotionSNNv2Controller})
