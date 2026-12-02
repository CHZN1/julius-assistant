"""Every julius module imports in a fresh interpreter, with nothing already loaded by other tests.

Found 2026-11-28: during the platform-layer move, julius/music/library.py used `platforms` and julius/platforms/base.py
used `Any` at import time before importing them, and evals/music_filename_eval.py died with NameError. Tests that import
a module after others have loaded it can miss that; a fresh interpreter per module can't.
"""

import json
import pkgutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROBE = """
import importlib, json, sys, traceback
out = {}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
        out[name] = "ok"
    except ModuleNotFoundError as e:
        # a third-party package this machine lacks (CI's Linux runner) is not this test's business; a julius one is
        out[name] = "missing:" + str(e.name) if not str(e.name).startswith("julius") else traceback.format_exc()
    except Exception:
        out[name] = traceback.format_exc()
print(json.dumps(out))
"""

# workers that run under their own interpreter with their own pinned packages, never in the service's
OWN_INTERPRETER = {"julius.audio.tts_worker"}


def modules():
    import julius

    return sorted(
        m.name
        for m in pkgutil.walk_packages(julius.__path__, "julius.")
        if not m.name.endswith("__main__") and m.name not in OWN_INTERPRETER
    )


def import_fresh(names):
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", PROBE, *names],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return json.loads(r.stdout.strip().splitlines()[-1])


class FreshImports(unittest.TestCase):
    def test_the_modules_from_the_2026_11_28_name_errors(self):
        got = import_fresh(["julius.platforms.base", "julius.music.library"])
        for name, result in got.items():
            self.assertFalse(result.startswith("Traceback"), f"{name}:\n{result}")

    def test_every_julius_module_imports_on_its_own(self):
        names = modules()
        self.assertIn("julius.music.library", names)
        broken = {}
        # one interpreter per module, so no module is helped by another's imports
        for name in names:
            result = import_fresh([name])[name]
            if result.startswith("Traceback"):
                broken[name] = result.strip().splitlines()[-1]
        self.assertEqual(broken, {}, "modules that fail to import on their own")

    def test_the_music_filename_eval_starts(self):
        r = subprocess.run(
            [sys.executable, "-W", "ignore", "evals/music_filename_eval.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
