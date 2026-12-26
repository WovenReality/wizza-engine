"""Offline checks for the experimental AMD start path. No GPU or model required."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_amd
import wizza_qwen4 as q


class AmdTest(unittest.TestCase):
    def test_no_cuda_settings_survive(self):
        cfg = dict(exe="bin/amd/wizza-engine.exe", backend="cuda", auto_tune=True,
                   env={"WIZZA_SM89_PERF": "1"},
                   args=["--pack", "p", "--native", "n", "--draft", "dflash2", "--kv-grow",
                         "--pcie-frac", "0", "--ple-gguf", "x", "--ple-io", "mmap"])
        with patch.dict(os.environ, {"WIZZA_AMD_DRAFT": ""}):
            out = wizza_amd.configure(cfg)
        self.assertEqual(out["args"][:8], ["--pack", "p", "--native", "n", "--ple-gguf", "x", "--ple-io", "mmap"])
        for flag in ("--draft", "--kv-grow", "--pcie-frac"):
            self.assertNotIn(flag, out["args"])
        self.assertFalse(any(k.startswith("WIZZA_") for k in out["env"]))
        self.assertFalse(out["auto_tune"])
        self.assertEqual(cfg["backend"], "cuda")

    def test_mtp_can_be_turned_off(self):
        cfg = dict(args=["--pack", "p", "--mtp", "m"], env={})
        for value, on in (("off", False), ("", True), ("mtp", True)):
            with patch.dict(os.environ, {"WIZZA_AMD_DRAFT": value}):
                out = wizza_amd.configure(cfg)
            self.assertEqual("--mtp" in out["args"], on)
            self.assertEqual(out["args"].count("--spec"), 1)
            self.assertEqual(out["drafting"], "mtp" if on else "none")
            self.assertEqual(out["drafter_label"], "MTP" if on else "No drafting")

    def test_mtp_needs_the_layer(self):
        with patch.dict(os.environ, {"WIZZA_AMD_DRAFT": ""}):
            self.assertEqual(wizza_amd.configure(dict(args=["--pack", "p"], env={}))["drafting"], "none")

    def test_activate_only_without_nvidia(self):
        with tempfile.TemporaryDirectory() as tmp:
            for built, choice, nvidia, want in ((False, "", False, False), (True, "", False, True), (True, "", True, False),
                                                (True, "hip", True, True), (True, "cuda", False, False)):
                folder = Path(tmp) / str(built) / "bin/amd"
                folder.mkdir(parents=True, exist_ok=True)
                if built:
                    (folder / ("wizza-engine.exe" if os.name == "nt" else "wizza-engine")).touch()
                    (folder / "env.cmd").write_text('@set "PATH=/rocm/bin;%PATH%"\n')
                with patch.dict(os.environ, {"WIZZA_BACKEND": choice, "PATH": "/x"}), \
                        patch.object(wizza_amd, "_nvidia", return_value=nvidia):
                    self.assertEqual(wizza_amd.activate(folder.parents[1]), want)
                    if want:
                        self.assertEqual(os.environ["PATH"].split(os.pathsep)[0], "/rocm/bin")

    def test_telemetry(self):
        import wizza_amd_gpu as gpu
        log = gpu._Log()
        for i, v in ((gpu.EDGE, 61), (gpu.ACTIVITY, 97)):
            log.sensors[i].supported, log.sensors[i].value = 1, v
        self.assertEqual(gpu.from_sensors(log), {"util": 97, "temp": 61})
        text = ("device 0: AMD Radeon(TM) Graphics\n  arch gfx1036, 0.5 GiB, wave32\n  cannot run: x\n"
                "device 1: AMD Radeon RX 6700 XT\n  arch gfx1031, 12.0 GiB, wave32\n")
        self.assertEqual(gpu.parse_devices(text), ("AMD Radeon RX 6700 XT", "gfx1031"))
        with tempfile.TemporaryDirectory() as tmp:
            for card, total in (("card0", 512), ("card1", 12288)):
                mon = Path(tmp) / card / "device/hwmon/hwmon3"
                mon.mkdir(parents=True)
                for name, value in (("mem_info_vram_total", total * gpu.MIB), ("mem_info_vram_used", 100 * gpu.MIB),
                                    ("gpu_busy_percent", 50)):
                    (mon.parents[1] / name).write_text(str(value))
                (mon / "temp1_input").write_text("61000")
                (mon / "power1_average").write_text("150000000")
            got = gpu.AmdGpu(source=gpu._Sysfs(tmp)).read()
        self.assertEqual((got["mem_total"], got["util"], got["temp"], got["power"]), (12288 * gpu.MIB, 50, 61, 150))
        self.assertNotIn("power_limit", got)

    def test_q8_blocks(self):
        import numpy as np
        x = np.random.default_rng(0).normal(size=4096).astype(np.float32)
        x[:32] = 0
        raw = q.q8_blocks(x)
        self.assertEqual(len(raw), 4096 // 32 * 34)
        y = q.pack.dequantize_to_f32(np.frombuffer(raw, np.uint8), "Q8_0", 4096)
        self.assertLess(np.abs(x - y).max(), np.abs(x).max() / 127)
        with self.assertRaises(q.Unsupported):
            q.q8_blocks(np.full(32, np.nan))

    def test_engine_choice(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(q, "expert_support", return_value=""):
            for value, folder in (("hip", "amd"), ("", "bin")):
                with patch.dict(os.environ, {"WIZZA_BACKEND": value}):
                    self.assertEqual(q.expert_runtime(Path(tmp), None)[0].parent.name, folder)


if __name__ == "__main__":
    unittest.main()
