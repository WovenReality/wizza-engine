"""First-run settings for the experimental AMD (HIP) engine. See docs/amd-hip.md."""

import os
from pathlib import Path
import re
import sys

KEEP = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--ple-io", "--expert-profile")


def mtp_requested():
    """On unless start-amd.cmd got nomtp. Models without the layer run without it."""
    return os.environ.get("WIZZA_AMD_DRAFT", "").lower() not in ("off", "0", "none")


DRAFT_FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")


def _draft(folder):
    """Shape, size and model family of an extracted draft layer. Raises when it is incomplete."""
    folder = Path(folder)
    if not all((folder / n).is_file() for n in DRAFT_FILES):
        raise ValueError(f"no extracted draft layer in {folder}. Start that model once first")
    rows = (line.split() for line in (folder / "experts.txt").read_text(encoding="ascii").splitlines())
    facts = {r[0]: r[1] for r in rows if len(r) == 2}
    size = int(facts["n_expert"]) * int(facts["blob_bytes"])
    if (folder / "experts.bin").stat().st_size != size:
        raise ValueError(f"the draft layer in {folder} is incomplete")
    return tuple(facts[k] for k in ("n_expert", "n_embd", "n_ff")), size


def _family(model):
    """'Name-AD-IQ3_S-00001-of-00002.gguf' -> 'Name'. None without that naming."""
    names = {re.split(r"-AD-", g.name, maxsplit=1)[0] for g in Path(model).glob("*-AD-*.gguf")}
    return names.pop() if len(names) == 1 else None


def draft_folder(own):
    """The draft layer to load.

    A larger quantization can carry a Q8_0 draft layer. It crashed the first reply on an RX 6700 XT,
    and the smaller layer of AD-IQ2_XS did not. So use the smallest one already extracted for the
    same model. Drafts are guesses that the target checks: this changes speed, not quality.
    WIZZA_AMD_DRAFT_FROM=<model folder> picks one, =own keeps the model's own layer.
    """
    source = os.environ.get("WIZZA_AMD_DRAFT_FROM", "").strip().strip('"')
    if source.lower() == "own":
        return own
    try:
        shape, size = _draft(own)
    except (OSError, KeyError, ValueError):
        return own
    model = Path(own).parent.parent
    if source:
        root = Path(source)
        roots = [root if root.is_absolute() else Path(__file__).resolve().parent.parent / root]
    else:
        family = _family(model)
        roots = [d for d in sorted(model.parent.iterdir())
                 if d != model and d.is_dir() and _family(d) == family] if family else []
    best = None
    for root in roots:
        try:
            other_shape, other_size = _draft(root / "pack" / "nextn")
            if other_shape != shape:
                raise ValueError("its draft layer has a different shape")
        except (OSError, KeyError, ValueError) as exc:
            if source:
                print(f"[wizza] WIZZA_AMD_DRAFT_FROM ignored: {exc}", flush=True)
            continue
        if source or other_size < (best[0] if best else size):
            best = other_size, root
    if best is None:
        return own
    print(f"[wizza] Draft layer borrowed from {best[1].name}", flush=True)
    return str(best[1] / "pack" / "nextn")


def _ram_bytes():
    if sys.platform != "win32":
        return 0
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail", "v_total", "v_avail", "ext")]
    status = Status(length=ctypes.sizeof(Status))
    return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0


def pin_reserve(native):
    """Extra locked-memory headroom in MiB for a model that would use up the driver's limit.

    Windows let the AMD driver lock about 14 GiB of 32 GiB. A model with more expert data than that
    left too little for later buffers and the engine stopped. The engine's own reserve is 640 MiB.
    """
    try:
        return 1536 if 0 < _ram_bytes() * 0.4 < Path(native).stat().st_size else 0
    except OSError:
        return 0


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
    model's MTP layer. Every draft is checked by the target model.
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
    reserve = pin_reserve(old[old.index("--native") + 1]) if "--native" in old else 0
    if reserve and not os.environ.get("WIZZA_PIN_RESERVE_MIB"):
        env["WIZZA_PIN_RESERVE_MIB"] = str(reserve)
    mtp = "--mtp" in old and mtp_requested()
    if mtp:
        args += ["--mtp", draft_folder(old[old.index("--mtp") + 1]), "--spec", "4", "--spec-min-p", "0.5"]
        # Draft length by measured cost. Strata measured a gain on the RX 6700 XT.
        env["WIZZA_SPEC_COST"] = "1"
    else:
        args += ["--spec", "2"]
    return {**cfg, "args": args, "backend": "hip", "drafting": "mtp" if mtp else "none", "auto_tune": False,
            "drafter_label": "MTP" if mtp else "No drafting",
            "engine_ready_s": 900, "max_context": context, "lib_dirs": ["bin/amd"],
            "engine_brand": "WIZZA ENGINE - AMD HIP (EXPERIMENTAL)", "env": env}
