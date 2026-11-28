"""The platform layer (julius/platforms): the Mac implementation builds exactly the commands Julius always ran, other
platforms import cleanly and say what's missing, and no Mac-only command is built outside the layer."""

import ast
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from julius import platforms
from julius.platforms import base, mac

ROOT = Path(__file__).resolve().parent.parent
DOM = f"gui/{os.getuid()}"


class MacCommands(unittest.TestCase):
    """Each expected list is copied from the caller's code before the move (2026-11-28)."""

    def setUp(self):
        self.m = mac.Mac()

    def test_launchd(self):
        s = self.m.services
        self.assertEqual(s.domain(), DOM)
        self.assertEqual(s.load(Path("/x/a.plist")), ["launchctl", "bootstrap", DOM, "/x/a.plist"])
        self.assertEqual(s.unload("L"), ["launchctl", "bootout", f"{DOM}/L"])
        self.assertEqual(s.enable("L"), ["launchctl", "enable", f"{DOM}/L"])
        self.assertEqual(s.disable("L"), ["launchctl", "disable", f"{DOM}/L"])
        self.assertEqual(s.describe("L"), ["launchctl", "print", f"{DOM}/L"])
        self.assertEqual(s.signal("L", "SIGUSR1"), ["launchctl", "kill", "SIGUSR1", f"{DOM}/L"])
        self.assertEqual(s.restart("L"), ["launchctl", "kickstart", "-k", f"{DOM}/L"])

    def test_hotkey_helper_build(self):
        self.assertEqual(
            self.m.helpers.compile(Path("/s/hotkeyd.c"), Path("/b/hk"), ("Carbon",)),
            ["/usr/bin/clang", "-O2", "/s/hotkeyd.c", "-framework", "Carbon", "-o", "/b/hk"],
        )

    def test_vision_helper_build(self):
        fw = (
            "AVFoundation",
            "CoreImage",
            "CoreMedia",
            "CoreVideo",
            "Foundation",
            "CoreGraphics",
            "Carbon",
            "Vision",
        )
        want = ["/usr/bin/clang", "-O2", "-fobjc-arc", "/s/visiond.m"]
        for f in fw:
            want += ["-framework", f]
        want += ["-sectcreate", "__TEXT", "__info_plist", "/s/Info.plist", "-o", "/b/vd"]
        got = self.m.helpers.compile(
            Path("/s/visiond.m"), Path("/b/vd"), fw, objc=True, info_plist=Path("/s/Info.plist")
        )
        self.assertEqual(got, want)

    def test_automation(self):
        self.assertEqual(
            self.m.automation.run_script(Path("/r/native/apple/bridge.js")),
            ["/usr/bin/osascript", "-l", "JavaScript", "/r/native/apple/bridge.js"],
        )

    def test_afconvert(self):
        a = self.m.audio
        self.assertEqual(a.name, "afconvert")
        # music/convert.py: wav 24-bit at 48 kHz, aiff 16-bit at the source rate
        self.assertEqual(
            a.pcm("afconvert", "/in.flac", "/out.wav", "wav", 24, 48000),
            ["afconvert", "-f", "WAVE", "-d", "LEI24@48000", "/in.flac", "/out.wav"],
        )
        self.assertEqual(
            a.pcm("afconvert", "/in.flac", "/out.aiff", "aiff", 16),
            ["afconvert", "-f", "AIFF", "-d", "BEI16", "/in.flac", "/out.aiff"],
        )
        # music/analysis.py: mono 16-bit at 22.05 kHz, by full path
        self.assertEqual(
            a.pcm("/usr/bin/afconvert", "/a.m4a", "/t.wav", "wav", 16, 22050, channels=1),
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@22050",
                "-c",
                "1",
                "/a.m4a",
                "/t.wav",
            ],
        )
        with (
            mock.patch("shutil.which", return_value=None),
            mock.patch.object(Path, "exists", return_value=True),
        ):
            self.assertFalse(a.available())
            self.assertEqual(a.path(), "/usr/bin/afconvert")

    def test_speech_worker(self):
        self.assertEqual(self.m.speech.tts_worker(True), "julius.platforms.mac_speech.worker")
        self.assertEqual(self.m.speech.tts_worker(False), "julius.audio.tts_worker")
        # slice 3: the worker's interpreter, as tts.py and wake/build_dataset.py built it before the move
        root = Path("/r")
        self.assertEqual(self.m.speech.worker_python(root, True), root / ".venv-mlx-tts/bin/python")
        self.assertEqual(
            self.m.speech.worker_python(root, False), root / ".venv-qwen-tts/bin/python"
        )
        self.assertEqual(
            self.m.speech.worker_command(root, True),
            ["/r/.venv-mlx-tts/bin/python", "-m", "julius.platforms.mac_speech.worker"],
        )
        self.assertEqual(
            self.m.speech.worker_command(root, False),
            ["/r/.venv-qwen-tts/bin/python", "-m", "julius.audio.tts_worker"],
        )

    def test_memory_pressure(self):
        mem = self.m.memory
        self.assertEqual(mem.pressure_command(), ["/usr/bin/memory_pressure", "-Q"])
        self.assertEqual(mem.swap_command(), ["/usr/sbin/sysctl", "vm.swapusage"])
        out = "The system has 17179869184 (1048576 pages with a page size of 16384).\nSystem-wide memory free percentage: 41%\n"
        self.assertEqual(mem.free_percent(out), 41)
        swap = "vm.swapusage: total = 3072.00M  used = 1830.25M  free = 1241.75M  (encrypted)\n"
        self.assertEqual(mem.swap_mb(swap), 1830.25)
        with self.assertRaises(AttributeError):
            mem.free_percent("nothing here")


class MacRecognition(unittest.TestCase):
    """Slice 2: Whisper on MLX. Fake engine modules record exactly what reaches mlx-whisper and mlx.core."""

    def fakes(self):
        calls = []
        mx = mock.Mock()
        mx.set_cache_limit.side_effect = lambda v: calls.append(("cache", v)) or 7
        mx.set_memory_limit.side_effect = lambda v: calls.append(("memory", v)) or 8
        mx.synchronize.side_effect = lambda: calls.append(("sync",))
        mx.clear_cache.side_effect = lambda: calls.append(("clear",))
        mx.random.seed.side_effect = lambda v: calls.append(("seed", v))
        whisper = mock.Mock()
        whisper.transcribe.side_effect = lambda audio, **k: (
            calls.append(("transcribe", audio, k)) or {"text": "hi"}
        )
        holder = mock.Mock(model="loaded", model_path="p")
        modules = {
            "mlx": mock.Mock(core=mx),
            "mlx.core": mx,
            "mlx_whisper": whisper,
            "mlx_whisper.transcribe": mock.Mock(ModelHolder=holder),
        }
        return calls, holder, mock.patch.dict(sys.modules, modules)

    def test_transcribe_passes_the_model_as_mlx_whisper_expects(self):
        calls, _holder, modules = self.fakes()
        with modules:
            r = mac.MlxWhisper().transcribe(
                "AUDIO", "mlx-community/m", language="en", no_speech_threshold=0.6
            )
        self.assertEqual(r, {"text": "hi"})
        self.assertEqual(
            calls,
            [
                (
                    "transcribe",
                    "AUDIO",
                    {
                        "path_or_hf_repo": "mlx-community/m",
                        "language": "en",
                        "no_speech_threshold": 0.6,
                    },
                )
            ],
        )

    def test_seed(self):
        calls, _holder, modules = self.fakes()
        with modules:
            mac.MlxWhisper().seed(1301)
        self.assertEqual(calls, [("seed", 1301)])

    def test_resources_set_limits_then_release_the_model(self):
        calls, holder, modules = self.fakes()
        with modules:
            with mac.MlxWhisper().resources(True):
                calls.append(("work",))
        self.assertEqual(
            calls,
            [
                ("cache", 128 * 1024**2),
                ("memory", 3 * 1024**3),
                ("work",),
                ("sync",),
                ("clear",),
                ("memory", 8),
                ("cache", 7),
            ],
        )
        self.assertIsNone(holder.model)
        self.assertIsNone(holder.model_path)

    def test_resident_model_is_kept(self):
        calls, holder, modules = self.fakes()
        with modules:
            with mac.MlxWhisper().resources(False):
                pass
        self.assertNotIn(("clear",), calls)
        self.assertEqual(holder.model, "loaded")


class OtherPlatforms(unittest.TestCase):
    def test_this_mac_gets_the_mac_implementation(self):
        if sys.platform == "darwin":
            self.assertIsInstance(platforms.current(), mac.Mac)

    def test_elsewhere_imports_work_and_features_say_what_is_missing(self):
        p = base.Unsupported("linux")
        self.assertFalse(p.audio.available())
        self.assertIsNone(p.audio.path())
        with self.assertRaises(platforms.PlatformUnsupported) as e:
            p.services.restart("com.julius.assistant")
        self.assertIn("Login services", str(e.exception))
        self.assertIn("linux", str(e.exception))
        self.assertFalse(p.recognition.available())
        with self.assertRaises(platforms.PlatformUnsupported):
            p.memory.pressure_command()
        with self.assertRaises(platforms.PlatformUnsupported):
            p.recognition.transcribe([], "model")


# Exact command strings that only the platform layer may write. A caller that needs one asks platforms.current().
MAC_ONLY = {
    "launchctl",
    "afconvert",
    "/usr/bin/osascript",
    "/usr/bin/clang",
    "-framework",
    "/usr/bin/memory_pressure",
    "/usr/sbin/sysctl",
    ".venv-mlx-tts/bin/python",
}
LAYER = ROOT / "julius" / "platforms"
MLX_PACKAGES = {"mlx", "mlx_whisper", "mlx_lm", "mlx_audio"}
# Not behind the layer yet (docs/PLATFORM.md). This list only shrinks; empty since slice 3 (2026-11-28).
MLX_STILL_TO_MOVE: set[str] = set()


class Boundary(unittest.TestCase):
    def test_no_mac_only_command_is_built_outside_the_layer(self):
        found = []
        for path in sorted((ROOT / "julius").rglob("*.py")):
            if LAYER in path.parents:
                continue
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if isinstance(node, ast.Constant) and node.value in MAC_ONLY:
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value!r}")
        self.assertEqual(found, [], "build these through julius.platforms.current()")

    def test_mlx_is_imported_only_by_the_layer_and_the_modules_still_to_move(self):
        found = []
        for path in sorted((ROOT / "julius").rglob("*.py")):
            rel = str(path.relative_to(ROOT))
            if LAYER in path.parents or rel in MLX_STILL_TO_MOVE:
                continue
            for node in ast.walk(ast.parse(path.read_text(), rel)):
                names = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else []
                )
                found += [
                    f"{rel}:{node.lineno} {n}" for n in names if n.split(".")[0] in MLX_PACKAGES
                ]
        self.assertEqual(
            found, [], "go through julius.platforms.current().recognition (or add an interface)"
        )


if __name__ == "__main__":
    unittest.main()
