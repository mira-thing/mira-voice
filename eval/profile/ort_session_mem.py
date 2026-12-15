#!/usr/bin/env python3
# attribute encoder memory: build one onnxruntime session per config in a fresh process, report RSS split
# usage: ort_session_mem.py <encoder.onnx> [<external_data_dir>]   (needs onnxruntime + onnx; pip ORT, not the device's 1.24.4)
import ctypes
import json
import os
import subprocess
import sys

CONFIGS = {
    "bytes_default": {},
    "path_default": {"path": 1},
    "bytes_arena_off": {"arena": 0},
    "bytes_noprepack": {"entries": {"session.disable_prepacking": "1"}},
    "bytes_graphopt_off": {"opt": "DISABLE_ALL"},
    "bytes_graphopt_basic": {"opt": "BASIC"},
    "path_external_data_mmap": {"path": 1, "external": 1},
    "path_ext_mmap_noprepack": {"path": 1, "external": 1, "entries": {"session.disable_prepacking": "1"}},
    "path_ext_mmap_noprepack_opt_off": {"path": 1, "external": 1, "opt": "DISABLE_ALL", "entries": {"session.disable_prepacking": "1"}},
}


def status():
    d = {}
    for ln in open("/proc/self/status"):
        k, _, v = ln.partition(":")
        if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
            d[k] = round(int(v.split()[0]) / 1024, 1)
    return d


def child(model, cfg):
    import onnxruntime as ort
    base = status()
    so = ort.SessionOptions()
    if cfg.get("arena") == 0:
        so.enable_cpu_mem_arena = False
    if "opt" in cfg:
        so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if cfg["opt"] == "BASIC"
                                       else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    for k, v in cfg.get("entries", {}).items():
        so.add_session_config_entry(k, v)
    so.intra_op_num_threads = 4
    src = model if cfg.get("path") else open(model, "rb").read()
    s = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    del src
    before = status()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    print(json.dumps({"baseline": base, "after_create": before, "after_trim": status()}))
    return s


if len(sys.argv) > 1 and sys.argv[1] == "--child":
    child(sys.argv[2], json.loads(sys.argv[3]))
    sys.exit(0)

model = sys.argv[1]
for name, cfg in CONFIGS.items():
    m = model
    if cfg.get("external"):
        import onnx
        from onnx.external_data_helper import convert_model_to_external_data
        m = os.path.join(sys.argv[2], "enc_ext.onnx")
        proto = onnx.load(model)
        convert_model_to_external_data(proto, all_tensors_to_one_file=True, location="enc_ext.data", size_threshold=1024)
        onnx.save(proto, m)
    r = subprocess.run([sys.executable, __file__, "--child", m, json.dumps(cfg)], capture_output=True, text=True)
    out = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    print(f"{name:26s}", out[-1] if out else r.stderr[-300:])
