"""First-run settings for the experimental AMD (HIP) engine. See docs/amd-hip.md."""

import os

KEEP = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile")


def mtp_requested():
    return os.environ.get("WIZZA_AMD_DRAFT", "").lower() == "mtp"


def configure(cfg, *, context=32768):
    """Keep the model files and drop every CUDA tuning choice.

    The engine picks its own defaults per AMD architecture. Drafting is off unless
    start-amd.cmd was given mtp, so a wrong answer has few possible causes.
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
            "engine_ready_s": 900, "max_context": context, "lib_dirs": ["bin/amd"],
            "engine_brand": "WIZZA ENGINE - AMD HIP (EXPERIMENTAL)", "env": env}
