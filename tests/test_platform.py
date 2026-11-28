"""The platform layer (julius/platforms): the Mac implementation builds exactly the commands Julius always ran, other
platforms import cleanly and say what's missing, and no Mac-only command is built outside the layer."""

import ast
import os
import re
import sys
import tempfile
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


class MacSlice4(unittest.TestCase):
    """Slice 4 (2026-11-28): each expected value is copied from the caller's code before the move."""

    def setUp(self):
        self.m = mac.Mac()

    def test_secrets_screen_drives_opener_processes(self):
        self.assertEqual(
            self.m.secrets.read_command("roy", "julius:X"),
            ["/usr/bin/security", "find-generic-password", "-a", "roy", "-s", "julius:X", "-w"],
        )
        self.assertEqual(
            self.m.screen.capture_command(Path("/t/s.jpg")),
            ["/usr/sbin/screencapture", "-x", "-t", "jpg", "-m", "/t/s.jpg"],
        )
        self.assertEqual(
            self.m.screen.capture_command(Path("/t/s.jpg"), 42),
            ["/usr/sbin/screencapture", "-x", "-t", "jpg", "-o", "-l42", "/t/s.jpg"],
        )
        self.assertEqual(self.m.volumes.root(), Path("/Volumes"))
        self.assertEqual(
            self.m.volumes.uuid_command("/Volumes/D"), ["diskutil", "info", "-plist", "/Volumes/D"]
        )
        import plistlib

        self.assertEqual(
            self.m.volumes.parse_uuid(plistlib.dumps({"VolumeUUID": "ab-cd"})), "AB-CD"
        )
        self.assertIsNone(self.m.volumes.parse_uuid(plistlib.dumps({})))
        self.assertEqual(self.m.opener.open_command("https://x"), ["open", "https://x"])
        self.assertEqual(
            self.m.processes.by_cwd_command(501),
            ["/usr/sbin/lsof", "-nP", "-a", "-u", "501", "-d", "cwd", "-Fpn"],
        )
        self.assertEqual(
            self.m.processes.with_environment_command(501),
            ["/bin/ps", "-Eww", "-u", "501", "-o", "pid=,command="],
        )

    def test_folders(self):
        f = self.m.folders
        self.assertEqual(f.logs(), Path("~/Library/Logs/Julius").expanduser())
        self.assertEqual(f.app_support(), Path("~/Library/Application Support/Julius").expanduser())
        private = f.private()
        for must in (
            "~/.ssh",
            "~/.julius",
            "~/Library/Keychains",
            "~/Library/Cookies",
            "/Library/Audio",
            "/Volumes",
        ):
            self.assertIn(must, private)
        self.assertEqual(len(private), 39)  # the same list the coding agent had before the move
        music = f.protected_music(Path("/Users/r"))
        for must in (
            "/Library/Audio",
            "/Applications",
            "/Users/r/Library/Application Support/Logic",
        ):
            self.assertIn(must, music)

    def test_sandbox(self):
        sb = self.m.sandbox
        self.assertEqual(sb.profile_name, "sandbox.sb")
        self.assertEqual(
            sb.wrap(["claude", "-p"], Path("/t/sandbox.sb")),
            ["/usr/bin/sandbox-exec", "-f", "/t/sandbox.sb", "claude", "-p"],
        )
        self.assertEqual(sb.system_path(), "/usr/bin:/bin:/usr/sbin:/sbin")
        self.assertEqual(sb.minimal_path(), "/usr/bin:/bin")
        self.assertEqual(
            sb.run_as_path(Path("/Users/c")),
            "/Users/c/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        )
        self.assertEqual(sb.shared_root(), Path("/Users/Shared/julius-code"))
        self.assertEqual(
            sb.wrappers(),
            ("/usr/local/libexec/julius/code-run", "/usr/local/libexec/julius/code-reap"),
        )
        self.assertEqual(
            sb.as_user("c", "/x/run", "id"), ["/usr/bin/sudo", "-n", "-u", "c", "/x/run", "id"]
        )
        text = sb.render(Path("/t"), [Path("/Users/r/.ssh")], None, Path("/a"), [Path("/a2")], None)
        self.assertEqual(
            text.splitlines(),
            [
                "(version 1)",
                "(allow default)",
                "(deny file-write*)",
                '(allow file-write* (subpath "/t") (literal "/dev/null") (literal "/dev/tty") (regex #"^/dev/(fd|tty)"))',
                '(deny file-read* (subpath "/Users/r/.ssh"))',
                '(deny file-read* (regex #"^/a/[^/]+/"))',
                '(deny file-read* (subpath "/a2"))',
                '(allow file-read* (subpath "/t"))',
                "(deny network*)",
            ],
        )
        self.assertIn(
            '(allow network-outbound (remote ip "localhost:8123"))',
            sb.render(Path("/t"), [], None, Path("/a"), [], 8123),
        )

    def test_launchd_jobs(self):
        s = self.m.services
        self.assertEqual(
            s.definition_path("L"), Path("~/Library/LaunchAgents/L.plist").expanduser()
        )
        self.assertEqual(
            s.default_path(Path("/py/bin")),
            "/py/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        )
        d = s.definition(
            base.Job(
                "L",
                ["p"],
                cwd="/w",
                at_load=True,
                keep_alive="after-crash",
                throttle_s=15,
                kind="interactive",
                gui_session=True,
                umask=0o077,
                nice=10,
                env={"A": "1"},
                stdout="/o",
                stderr="/e",
                calendar={"month": 11, "day": 9, "hour": 0, "minute": 15},
            )
        )
        self.assertEqual(
            d,
            {
                "Label": "L",
                "ProgramArguments": ["p"],
                "WorkingDirectory": "/w",
                "RunAtLoad": True,
                "KeepAlive": {"SuccessfulExit": False},
                "ThrottleInterval": 15,
                "ProcessType": "Interactive",
                "LimitLoadToSessionType": "Aqua",
                "Umask": 0o077,
                "Nice": 10,
                "EnvironmentVariables": {"A": "1"},
                "StandardOutPath": "/o",
                "StandardErrorPath": "/e",
                "StartCalendarInterval": {"Month": 11, "Day": 9, "Hour": 0, "Minute": 15},
            },
        )
        self.assertEqual(
            s.definition(base.Job("L", ["p"])), {"Label": "L", "ProgramArguments": ["p"]}
        )
        self.assertEqual(
            s.definition(base.Job("L", ["p"], keep_alive=True, at_load=False))["KeepAlive"], True
        )
        self.assertTrue(s.encode({"Label": "L"}).startswith(b"<?xml"))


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
        for feature in ("secrets", "screen", "volumes", "sandbox", "processes"):
            with self.assertRaises(platforms.PlatformUnsupported, msg=feature):
                getattr(p, feature).wrap([], Path("/x")) if feature == "sandbox" else getattr(
                    p, feature
                ).root()
        self.assertFalse(p.opener.available())  # callers fall back to the browser module
        self.assertEqual(p.folders.private(), [])  # placeholder folders, so modules still import
        self.assertTrue(str(p.folders.logs()).endswith(".julius/logs"))
        with self.assertRaises(platforms.PlatformUnsupported):
            p.recognition.transcribe([], "model")


LAYER = ROOT / "julius" / "platforms"
# What only the platform layer may write (slice 4, 2026-11-28: nothing Mac-only is allowed anywhere else in julius/).
MAC_PATH = re.compile(
    r"^(/usr/(s?bin|local/libexec)|/s?bin/|/Library\b|/System\b|/Applications\b|/Users/|/Volumes\b|/opt/homebrew|~/Library\b)"
)
MAC_ONLY = {
    "launchctl",
    "afconvert",
    "/usr/bin/osascript",
    "/usr/bin/clang",
    "-framework",
    "/usr/bin/memory_pressure",
    "/usr/sbin/sysctl",
    ".venv-mlx-tts/bin/python",
    "diskutil",
    "screencapture",
    "sandbox-exec",
    "osascript",
    "pbcopy",
    "pbpaste",
    "mdfind",
    "defaults",
    "caffeinate",
    "pmset",
    "afplay",
}
# a command list that starts with one of these is a Mac tool being run
MAC_TOOLS = {
    "open",
    "say",
    "diskutil",
    "osascript",
    "launchctl",
    "security",
    "pbcopy",
    "afplay",
    "caffeinate",
    "pmset",
    "defaults",
    "mdfind",
}
MAC_MODULES = {
    "mlx",
    "mlx_whisper",
    "mlx_lm",
    "mlx_audio",
    "plistlib",
    "AppKit",
    "Foundation",
    "Quartz",
    "objc",
}


def boundary_problems(root: Path) -> list[str]:
    """Everything Mac-only in root/julius outside root/julius/platforms. Docstrings and comments don't count."""
    found = []
    layer = root / "julius" / "platforms"
    for path in sorted((root / "julius").rglob("*.py")):
        if layer in path.parents:
            continue
        rel = str(path.relative_to(root))
        tree = ast.parse(path.read_text(), rel)
        docs = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
        }
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                if n.value in MAC_ONLY or MAC_PATH.search(n.value):
                    found.append(f"{rel}:{n.lineno} string {n.value[:60]!r}")
            elif isinstance(n, (ast.List, ast.Tuple)) and len(n.elts) > 1:
                head = n.elts[0]
                # an argv holds only strings and names; ("open", [notes]) in music theory is a chord voicing
                argv_like = not any(
                    isinstance(e, (ast.List, ast.Tuple, ast.Dict, ast.Set)) for e in n.elts
                )
                if argv_like and isinstance(head, ast.Constant) and head.value in MAC_TOOLS:
                    found.append(f"{rel}:{n.lineno} runs {head.value!r}")
            elif (
                isinstance(n, ast.Attribute)
                and n.attr == "platform"
                and getattr(n.value, "id", "") == "sys"
            ):
                found.append(f"{rel}:{n.lineno} checks sys.platform")
            names = (
                [a.name for a in n.names]
                if isinstance(n, ast.Import)
                else [n.module or ""]
                if isinstance(n, ast.ImportFrom)
                else []
            )
            found += [
                f"{rel}:{n.lineno} imports {m}" for m in names if m.split(".")[0] in MAC_MODULES
            ]
    return found


class Boundary(unittest.TestCase):
    def test_nothing_mac_only_outside_the_layer(self):
        self.assertEqual(
            boundary_problems(ROOT),
            [],
            "go through julius.platforms.current() (or add an interface)",
        )

    def test_the_check_finds_what_the_old_code_had(self):
        """The same rules, run on a copy with Mac-only code put back, must complain (so the test above can fail)."""
        with tempfile.TemporaryDirectory() as d:
            mod = Path(d) / "julius" / "x.py"
            mod.parent.mkdir()
            mod.write_text(
                "import sys\nimport plistlib\nimport mlx.core\n"
                'A = ["open", url]\nB = "/usr/bin/sandbox-exec"\nC = "~/Library/Logs/Julius"\n'
                'D = sys.platform == "darwin"\nE = "diskutil"\n'
                'def f():\n    "Docstrings may say ~/Library/Logs."\n'
            )
            found = boundary_problems(Path(d))
        self.assertEqual(len(found), 7, found)


if __name__ == "__main__":
    unittest.main()
