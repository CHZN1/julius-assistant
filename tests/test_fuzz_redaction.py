"""No token reaches a fuzz results file or the fuzz log (scripts/fuzz_ports.py).

A fake "real" ~/.julius/ui_token is planted, and the fuzzer's own throwaway token is used in real requests; every
file the fuzzer writes (with the base64 request data decoded) and everything it prints must hold neither.
"""

import argparse
import base64
import contextlib
import importlib.util
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("fuzz_ports", ROOT / "scripts" / "fuzz_ports.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def everything_written(folder: Path) -> bytes:
    """All the bytes in the results folder, with each finding's request data decoded too."""
    out = []
    for f in folder.rglob("*"):
        if f.is_file():
            raw = f.read_bytes()
            out.append(raw)
            with contextlib.suppress(ValueError, KeyError, TypeError):
                out.append(base64.b64decode(json.loads(raw)["data"]))
    return b"\n".join(out)


class FuzzRedaction(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.real = secrets.token_urlsafe(32)
        planted = self.dir / "real_ui_token"
        planted.write_text(self.real + "\n")
        patcher = mock.patch.object(fp, "real_token_files", lambda: [planted])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.t = fp.Targets(self.dir / "servers")
        self.addCleanup(self.t.ui.stop)
        self.addCleanup(self.t.feed.stop)
        self.addCleanup(self.t.panel.stop)
        self.out = self.dir / "out"
        self.out.mkdir()

    def assert_clean(self, blob: bytes):
        for name, tok in (("the real token", self.real), ("the fuzz token", self.t.token)):
            self.assertNotIn(tok.encode(), blob, f"{name} reached a results file or the log")
            # nor a long piece of it (a mutated token)
            self.assertNotIn(
                tok.encode()[4:20], blob, f"a piece of {name} reached a results file or the log"
            )

    def test_redactor_covers_exact_cut_and_changed_tokens(self):
        r = self.t.redact
        tok, real = self.t.token.encode(), self.real.encode()
        data = (
            b"Authorization: Bearer " + tok + b"\x1f\r\n"
            b"X: " + real + b"\r\n"
            b"Sec-WebSocket-Protocol: julius.token." + tok[:30] + b"\r\n"
            b"Y: " + tok[:20] + b"!" + tok[21:] + b"\r\n"
        )
        got = r.bytes(data)
        self.assert_clean(got)
        self.assertIn(b"Bearer <TOKEN>\x1f", got)
        self.assertFalse(r.leaks(got))

    def test_home_folder_is_not_written(self):
        home = str(Path.home())
        self.assertNotIn(home, self.t.redact.text(f"findings in {home}/dev/x"))

    def test_a_finding_from_a_real_request_is_written_redacted_and_replays(self):
        fz = fp.Fuzzer(self.t, self.out, seed=1)
        request = fp.ui_seeds(self.t)[8] + b"X-Planted: " + self.real.encode()
        outcome, resp = fp.exchange(self.t.ui.port, request)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            fz.found(
                "auth-bypass",
                "ui",
                request,
                resp[:300].decode("latin-1") + self.t.token + self.real,
            )
        self.assert_clean(everything_written(self.out) + printed.getvalue().encode())
        # the redacted file still replays: <TOKEN> becomes this run's token again
        f = json.loads(next(self.out.glob("finding-*.json")).read_text())
        back = fp.restore_for_replay(base64.b64decode(f["data"]), self.t)
        self.assertIn(b"Bearer " + self.t.token.encode(), back)

    def test_a_short_run_writes_and_prints_no_token(self):
        args = argparse.Namespace(seconds=3, out=str(self.out), seed=7, check_s=1.0, workers=1)
        printed = io.StringIO()
        with (
            contextlib.redirect_stdout(printed),
            mock.patch.object(fp, "Targets", lambda root: self.t),
        ):
            fp.run(args)
        self.assertTrue((self.out / "summary.json").exists())
        self.assert_clean(everything_written(self.out) + printed.getvalue().encode())

    def test_a_finding_that_would_leak_is_not_written(self):
        fz = fp.Fuzzer(self.t, self.out, seed=1)
        with (
            mock.patch.object(self.t.redact, "bytes", lambda d: d),
            self.assertRaises(RuntimeError),
        ):
            fz.found("auth-bypass", "ui", b"Bearer " + self.t.token.encode(), "")
        self.assertEqual(list(self.out.glob("finding-*")), [])


if __name__ == "__main__":
    unittest.main()
