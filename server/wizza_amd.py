"""First-run settings for the experimental AMD (HIP) engine. See docs/amd-hip.md."""

import os
from pathlib import Path
import re
import sys

KEEP = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile")


def mtp_requested():
    """On unless start-amd.cmd got nomtp. Models without the layer run without it."""
    return os.environ.get("WIZZA_AMD_DRAFT", "").lower() not in ("off", "0", "none")


def _nvidia():
    import ctypes
    try:
        ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        return True
    except OSError:
        return False


def activate(root):
    """Let WIZZA.cmd use the AMD engine. Only when it is built and there is no NVIDIA driver.

    WIZZA_BACKEND=cuda keeps the old behavior, WIZZA_BACKEND=hip skips the driver check.
    """
    folder = Path(root) / "bin" / "amd"
    chosen = os.environ.get("WIZZA_BACKEND", "").lower()
    if chosen not in ("", "hip", "amd") or not (folder / ("wizza-engine.exe" if os.name == "nt" else "wizza-engine")).is_file():
        return False
    if not chosen and _nvidia():
        return False
    os.environ["WIZZA_BACKEND"] = "hip"
    try:  # native-v2/build-amd.cmd records where the ROCm libraries are.
        line = (folder / "env.cmd").read_text(encoding="mbcs" if sys.platform == "win32" else "utf-8")
        found = re.search(r'"PATH=(.+?);%PATH%"', line)
        if found and found[1] not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = found[1] + os.pathsep + os.environ.get("PATH", "")
    except OSError:
        pass
    return True


def configure(cfg, *, context=32768):
    """Keep the model files and drop every CUDA tuning choice.

    The engine picks its own defaults per AMD architecture. Drafting uses the
    model's own MTP layer. Every draft is checked by the target model.
    """
    old, args = cfg["args"], []
    for flag in KEEP:
        if flag in old:
            args += [flag, old[old.index(flag) + 1]]
    args += ["--expert-cache", "auto", "--prefill", "auto", "--kv", "int8",
             "--max-context", str(context), "--suffix-draft", "0",
             "--conversation-cache-mib", "1024", "--conversation-cache-min-free-mib", "4096"]
    # Strata: avoids a rare malformed AQL packet stop on RX 6000 cards.
    env = {"DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING": "0"}
    mtp = "--mtp" in old and mtp_requested()
    if mtp:
        args += ["--mtp", old[old.index("--mtp") + 1], "--spec", "4", "--spec-min-p", "0.5"]
        # Draft length by measured cost. Strata measured a gain on the RX 6700 XT.
        env["WIZZA_SPEC_COST"] = "1"
    else:
        args += ["--spec", "2"]
    return {**cfg, "args": args, "backend": "hip", "drafting": "mtp" if mtp else "none", "auto_tune": False,
            "drafter_label": "MTP" if mtp else "No drafting",
            "engine_ready_s": 900, "max_context": context, "lib_dirs": ["bin/amd"],
            "engine_brand": "WIZZA ENGINE - AMD HIP (EXPERIMENTAL)", "env": env}
