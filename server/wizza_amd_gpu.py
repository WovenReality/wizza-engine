"""AMD telemetry with the same interface as WizzaNvml. Read-only, standard library only.

Windows uses the driver's own ADL library (atiadlxx.dll). Linux reads amdgpu sysfs.
Values the driver does not report are left out rather than guessed.
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import re
import subprocess
import sys

MIB = 1048576
# ADL_PMLOG_SENSORS in AMD's adl_defines.h
EDGE, ACTIVITY, ASIC_POWER, LANES = 8, 19, 23, 41
SENSORS = 256


class _Sensor(ct.Structure):
    _fields_ = [("supported", ct.c_int), ("value", ct.c_int)]


class _Log(ct.Structure):
    _fields_ = [("size", ct.c_int), ("sensors", _Sensor * SENSORS)]


class _Memory(ct.Structure):
    _fields_ = [("size", ct.c_longlong), ("kind", ct.c_char * 256), ("bandwidth", ct.c_longlong),
                ("hyper", ct.c_longlong), ("invisible", ct.c_longlong), ("visible", ct.c_longlong)]


class _Adapter(ct.Structure):
    _fields_ = [("iSize", ct.c_int), ("index", ct.c_int), ("udid", ct.c_char * 256),
                ("bus", ct.c_int), ("device", ct.c_int), ("function", ct.c_int), ("vendor", ct.c_int),
                ("name", ct.c_char * 256), ("display", ct.c_char * 256), ("present", ct.c_int),
                ("exist", ct.c_int), ("driver", ct.c_char * 256), ("driver_ext", ct.c_char * 256),
                ("pnp", ct.c_char * 256), ("os_index", ct.c_int)]


def from_sensors(log):
    """Translate one ADL reading into the server's names."""
    def get(i):
        s = log.sensors[i]
        return s.value if s.supported else None
    pairs = (("util", get(ACTIVITY)), ("temp", get(EDGE)), ("power", get(ASIC_POWER)), ("pcie_width", get(LANES)))
    return {k: v for k, v in pairs if v is not None}


class _Adl:
    def __init__(self):
        self.lib = ct.CDLL("atiadlxx.dll")
        crt = ct.CDLL("msvcrt")
        crt.malloc.restype, crt.malloc.argtypes = ct.c_void_p, [ct.c_size_t]
        # ADL keeps this callback, so it must live as long as the context.
        self._malloc = ct.CFUNCTYPE(ct.c_void_p, ct.c_int)(lambda n: crt.malloc(n))
        self.ctx = ct.c_void_p()
        if self.lib.ADL2_Main_Control_Create(self._malloc, 1, ct.byref(self.ctx)):
            raise OSError("ADL did not start")
        count = ct.c_int()
        if self.lib.ADL2_Adapter_NumberOfAdapters_Get(self.ctx, ct.byref(count)) or count.value <= 0:
            raise OSError("ADL found no adapter")
        cards = (_Adapter * count.value)()
        if self.lib.ADL2_Adapter_AdapterInfo_Get(self.ctx, cards, ct.sizeof(cards)):
            raise OSError("ADL adapter list failed")
        best = None
        for card in cards:
            mem = _Memory()
            # One card appears once per display output. The most VRAM is the discrete card.
            if self.lib.ADL2_Adapter_MemoryInfo2_Get(self.ctx, card.index, ct.byref(mem)) or mem.size <= 0:
                continue
            if best is None or mem.size > best[0]:
                best = mem.size, card.index, card.name.decode("utf-8", "replace").strip()
        if best is None:
            raise OSError("ADL reported no video memory")
        self.total, self.index, self.name = best

    def read(self):
        out, log, used = {"mem_total": int(self.total)}, _Log(), ct.c_int()
        log.size = ct.sizeof(log)
        if not self.lib.ADL2_Adapter_DedicatedVRAMUsage_Get(self.ctx, self.index, ct.byref(used)):
            out["mem_used"] = used.value * MIB
            out["mem_free"] = max(0, out["mem_total"] - out["mem_used"])
        if not self.lib.ADL2_New_QueryPMLogData_Get(self.ctx, self.index, ct.byref(log)):
            out.update(from_sensors(log))
        return out


class _Sysfs:
    def __init__(self, root="/sys/class/drm"):
        best = None
        for dev in Path(root).glob("card[0-9]*/device"):
            total = self._int(dev / "mem_info_vram_total")
            if total and (best is None or total > best[0]):
                best = total, dev
        if best is None:
            raise OSError("No amdgpu card")
        self.total, self.dev = best
        self.hwmon = next(iter(sorted((self.dev / "hwmon").glob("hwmon*"))), None)
        try:
            self.name = (self.dev / "product_name").read_text().strip() or "AMD Radeon"
        except OSError:
            self.name = "AMD Radeon"

    @staticmethod
    def _int(path):
        try:
            return int(path.read_text())
        except (OSError, ValueError):
            return None

    def read(self):
        out = {"mem_total": self.total}
        used, util = self._int(self.dev / "mem_info_vram_used"), self._int(self.dev / "gpu_busy_percent")
        if used is not None:
            out.update(mem_used=used, mem_free=max(0, self.total - used))
        if util is not None:
            out["util"] = util
        if self.hwmon:
            for key, name, scale in (("temp", "temp1_input", 1000), ("power", "power1_average", 1e6),
                                     ("power_limit", "power1_cap", 1e6)):
                value = self._int(self.hwmon / name)
                if value is not None:
                    out[key] = value / scale
            if "temp" in out:
                out["temp"] = round(out["temp"])
        return out


def parse_devices(text):
    """(name, architecture) of the first card wizza-device can run."""
    for block in re.split(r"(?m)^(?=device \d+:)", text):
        found = re.match(r"device \d+: (.+)\n\s+arch (gfx\w+)", block)
        if found and "cannot run" not in block:
            return found[1].strip(), found[2]
    return None


class AmdGpu:
    def __init__(self, exe=None, *, source=None):
        self._source, self._name, self._arch = source, "AMD Radeon", ""
        if source is None:
            try:
                self._source = _Adl() if sys.platform == "win32" else _Sysfs()
            except (OSError, AttributeError):
                pass
        if self._source:
            self._name = self._source.name
        if exe:
            try:
                tool = Path(exe).with_name("wizza-device" + Path(exe).suffix)
                run = subprocess.run([str(tool), "--list-devices"], capture_output=True, text=True, timeout=30,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self._name, self._arch = parse_devices(run.stdout) or (self._name, "")
            except (OSError, subprocess.SubprocessError):
                pass

    def ok(self):
        return self._source is not None

    def name(self):
        return self._name

    def arch_label(self):
        return f"AMD HIP {self._arch}".strip()

    def read(self):
        try:
            return self._source.read() if self._source else {}
        except (OSError, AttributeError):
            return {}
