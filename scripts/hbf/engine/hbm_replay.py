"""Binding for the calibrated HBM model shared with the ns-3 reference."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import tempfile

MODEL_VERSION = "calibrated_hbm_v2"
FIELDS = ("peak_Bps", "total_pcs", "burst_bytes", "eff_read", "eff_write", "eff_rw",
          "base_lat_read_ns", "base_lat_write_ns", "small_req_pc_cap")
IDLE = (1 << 64) - 1


def config_values(row):
    values = tuple(float(row[key]) for key in FIELDS)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite calibrated HBM config")
    if any(not 1 <= values[index] < (1 << 32) for index in (1, 2)):
        raise ValueError("invalid HBM PC count or burst size")
    for index in (1, 2, 8):
        if values[index] != int(values[index]):
            raise ValueError(f"invalid HBM integer {FIELDS[index]}")
    if values[8] not in (0, 1):
        raise ValueError("invalid HBM small-request PC cap")
    return values[:1] + tuple(map(int, values[1:3])) + values[3:8] + (int(values[8]),)


@lru_cache(maxsize=1)
def _library():
    hbf_root = Path(__file__).resolve().parents[1]
    astra = hbf_root.parents[1] / "astra-sim-alibabacloud"
    source = astra / "astra-sim/system/memory/HbmCalibratedModel.cc"
    with tempfile.TemporaryDirectory(prefix="simai-hbm-replay-") as directory:
        output = Path(directory) / "hbm_replay.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-I", str(astra),
                        str(hbf_root / "cpp" / "hbm_replay_bridge.cc"), str(source), "-o", str(output)],
                       check=True)
        lib = ct.CDLL(str(output))
    signatures = {
        "create": (ct.c_void_p, (ct.c_double, ct.c_uint32, ct.c_uint32, *([ct.c_double] * 5), ct.c_bool)),
        "destroy": (None, (ct.c_void_p,)),
        "submit": (ct.c_uint64, (ct.c_void_p, ct.c_uint64, ct.c_bool, ct.c_uint64, ct.c_uint64)),
        "step": (ct.c_bool, (ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_uint64),
                            ct.POINTER(ct.POINTER(ct.c_uint64)), ct.POINTER(ct.c_size_t))),
    }
    for name, (result, arguments) in signatures.items():
        fn = getattr(lib, "hbm_replay_" + name)
        fn.restype, fn.argtypes = result, arguments
    return lib


class CalibratedHbm:
    def __init__(self, config):
        self.lib = _library()
        self.handle = self.lib.hbm_replay_create(*config_values(config))
        if not self.handle:
            raise ValueError("invalid calibrated HBM config")

    def close(self):
        if self.handle:
            self.lib.hbm_replay_destroy(self.handle)
            self.handle = None

    def submit(self, tick, amount, write, event_id):
        if amount <= 0:
            raise ValueError("calibrated HBM replay expects a positive transfer size")
        next_tick = self.lib.hbm_replay_submit(self.handle, amount, write, tick, event_id)
        if next_tick == IDLE:
            raise RuntimeError("calibrated HBM rejected a replay transfer")
        return next_tick

    def step(self, tick):
        next_tick = ct.c_uint64()
        ids = ct.POINTER(ct.c_uint64)()
        size = ct.c_size_t()
        if not self.lib.hbm_replay_step(self.handle, tick, ct.byref(next_tick),
                                        ct.byref(ids), ct.byref(size)):
            raise RuntimeError("calibrated HBM replay failed to advance")
        return next_tick.value, ids[:size.value]
