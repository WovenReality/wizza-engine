"""First-run settings for the experimental AMD (HIP) engine. See docs/amd-hip.md."""

KEEP = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile")


def configure(cfg, *, context=32768):
    """Keep the model files and drop every CUDA tuning choice.

    The engine picks its own defaults per AMD architecture. No drafting and no
    AutoTune, so a wrong answer has as few possible causes as we can manage.
    """
    old, args = cfg["args"], []
    for flag in KEEP:
        if flag in old:
            args += [flag, old[old.index(flag) + 1]]
    args += ["--expert-cache", "auto", "--prefill", "auto", "--kv", "int8",
             "--max-context", str(context), "--spec", "2", "--suffix-draft", "0",
             "--conversation-cache-mib", "1024", "--conversation-cache-min-free-mib", "4096"]
    return {**cfg, "args": args, "backend": "hip", "drafting": "none", "auto_tune": False,
            "engine_ready_s": 900, "max_context": context, "lib_dirs": ["bin/amd"],
            "engine_brand": "WIZZA ENGINE - AMD HIP (EXPERIMENTAL)",
            # Strata: avoids a rare malformed AQL packet stop on RX 6000 cards.
            "env": {"DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING": "0"}}
