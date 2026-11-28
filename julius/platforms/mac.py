"""macOS: the behaviour Julius has always had. Every command here is the same, argument for argument, as the one each
caller used to build itself (tests/test_platform.py pins each one)."""

import gc
import importlib
import os
import plistlib
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from julius.platforms import base


class Launchd(base.LoginServices):
    def definition_path(self, label: str) -> Path:
        return Path("~/Library/LaunchAgents").expanduser() / f"{label}.plist"

    def definition(self, job: base.Job) -> dict[str, Any]:
        d: dict[str, Any] = {"Label": job.label, "ProgramArguments": list(job.program)}
        if job.cwd is not None:
            d["WorkingDirectory"] = job.cwd
        if job.calendar is not None:
            d["StartCalendarInterval"] = {k.capitalize(): v for k, v in job.calendar.items()}
        if job.at_load is not None:
            d["RunAtLoad"] = job.at_load
        if job.keep_alive is not None:
            d["KeepAlive"] = (
                {"SuccessfulExit": False} if job.keep_alive == "after-crash" else job.keep_alive
            )
        if job.throttle_s is not None:
            d["ThrottleInterval"] = job.throttle_s
        if job.kind is not None:
            d["ProcessType"] = {"interactive": "Interactive", "background": "Background"}[job.kind]
        if job.gui_session:
            d["LimitLoadToSessionType"] = "Aqua"
        if job.umask is not None:
            d["Umask"] = job.umask
        if job.nice is not None:
            d["Nice"] = job.nice
        if job.env is not None:
            d["EnvironmentVariables"] = dict(job.env)
        if job.stdout is not None:
            d["StandardOutPath"] = job.stdout
        if job.stderr is not None:
            d["StandardErrorPath"] = job.stderr
        return d

    def encode(self, definition: dict[str, Any]) -> bytes:
        return plistlib.dumps(definition)

    def default_path(self, python_dir: Path) -> str:
        return f"{python_dir}:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    def domain(self) -> str:
        return f"gui/{os.getuid()}"

    def load(self, definition: Path) -> list[str]:
        return ["launchctl", "bootstrap", self.domain(), str(definition)]

    def unload(self, label: str) -> list[str]:
        return ["launchctl", "bootout", f"{self.domain()}/{label}"]

    def enable(self, label: str) -> list[str]:
        return ["launchctl", "enable", f"{self.domain()}/{label}"]

    def disable(self, label: str) -> list[str]:
        return ["launchctl", "disable", f"{self.domain()}/{label}"]

    def describe(self, label: str) -> list[str]:
        return ["launchctl", "print", f"{self.domain()}/{label}"]

    def signal(self, label: str, signal: str) -> list[str]:
        return ["launchctl", "kill", signal, f"{self.domain()}/{label}"]

    def restart(self, label: str) -> list[str]:
        return ["launchctl", "kickstart", "-k", f"{self.domain()}/{label}"]


class Clang(base.NativeHelpers):
    def compile(
        self,
        source: Path,
        binary: Path,
        frameworks: tuple[str, ...] = (),
        objc: bool = False,
        info_plist: Path | None = None,
    ) -> list[str]:
        cmd = ["/usr/bin/clang", "-O2"] + (["-fobjc-arc"] if objc else []) + [str(source)]
        for f in frameworks:
            cmd += ["-framework", f]
        if info_plist is not None:  # the camera usage text macOS shows
            cmd += ["-sectcreate", "__TEXT", "__info_plist", str(info_plist)]
        return cmd + ["-o", str(binary)]


class Osascript(base.Automation):
    def run_script(self, script: Path) -> list[str]:
        return ["/usr/bin/osascript", "-l", "JavaScript", str(script)]


class Afconvert(base.AudioConverter):
    name = "afconvert"

    def available(self) -> bool:
        return bool(shutil.which("afconvert"))

    def path(self) -> str | None:
        return shutil.which("afconvert") or (
            "/usr/bin/afconvert" if Path("/usr/bin/afconvert").exists() else None
        )

    def pcm(
        self,
        exe: str,
        src: str,
        dst: str,
        container: str,
        bits: int,
        rate: int | None = None,
        channels: int | None = None,
    ) -> list[str]:
        fileformat = "WAVE" if container == "wav" else "AIFF"
        order = "LE" if container == "wav" else "BE"
        data = f"{order}I{bits}" + (f"@{rate}" if rate else "")
        return (
            [exe, "-f", fileformat, "-d", data]
            + (["-c", str(channels)] if channels else [])
            + [str(src), str(dst)]
        )


class MlxSpeech(base.Speech):
    def tts_worker(self, native: bool) -> str:
        return "julius.platforms.mac_speech.worker" if native else "julius.audio.tts_worker"

    def worker_python(self, root: Path, native: bool) -> Path:
        return root / (".venv-mlx-tts/bin/python" if native else ".venv-qwen-tts/bin/python")


class MemoryPressure(base.Memory):
    def pressure_command(self) -> list[str]:
        return ["/usr/bin/memory_pressure", "-Q"]

    def free_percent(self, output: str) -> int:
        return int(re.search(r"free percentage: (\d+)%", output).group(1))  # type: ignore[union-attr]

    def swap_command(self) -> list[str]:
        return ["/usr/sbin/sysctl", "vm.swapusage"]

    def swap_mb(self, output: str) -> float:
        return float(re.search(r"used = ([\d.]+)M", output).group(1))  # type: ignore[union-attr]


class MlxWhisper(base.Recognition):
    """mlx-whisper, with the memory limits and model release Julius has always used around each recognition."""

    def preload(self) -> None:
        import mlx_whisper  # noqa: F401

    def transcribe(self, audio: Any, model: str, **options: Any) -> dict:
        import mlx_whisper

        return mlx_whisper.transcribe(audio, path_or_hf_repo=model, **options)

    @contextmanager
    def resources(self, release_model: bool = True) -> Iterator[None]:
        import mlx.core as mx

        previous_cache = mx.set_cache_limit(128 * 1024**2)
        previous_memory = mx.set_memory_limit(3 * 1024**3)
        try:
            yield
        finally:
            try:
                mx.synchronize()
                if release_model:
                    holder = importlib.import_module("mlx_whisper.transcribe").ModelHolder
                    holder.model = None
                    holder.model_path = None
                    gc.collect()
                    mx.clear_cache()
            finally:
                mx.set_memory_limit(previous_memory)
                mx.set_cache_limit(previous_cache)

    def seed(self, value: int) -> None:
        import mlx.core as mx

        mx.random.seed(value)


class Keychain(base.Secrets):
    def read_command(self, account: str, service: str) -> list[str]:
        return ["/usr/bin/security", "find-generic-password", "-a", account, "-s", service, "-w"]


class Screencapture(base.Screen):
    def capture_command(self, out: Path, window_id: int | None = None) -> list[str]:
        cmd = ["/usr/sbin/screencapture", "-x", "-t", "jpg"]
        cmd += ["-m"] if window_id is None else ["-o", f"-l{int(window_id)}"]
        return [*cmd, str(out)]


class Diskutil(base.Volumes):
    def root(self) -> Path:
        return Path("/Volumes")

    def uuid_command(self, mount: str) -> list[str]:
        return ["diskutil", "info", "-plist", mount]

    def parse_uuid(self, output: bytes) -> str | None:
        return (plistlib.loads(output).get("VolumeUUID") or "").upper() or None


class Open(base.Opener):
    def open_command(self, url: str) -> list[str]:
        return ["open", url]  # a list, no shell


class MacFolders(base.Folders):
    def logs(self) -> Path:
        return Path("~/Library/Logs/Julius").expanduser()

    def app_support(self) -> Path:
        return Path("~/Library/Application Support/Julius").expanduser()

    def private(self) -> list[str]:
        return [
            "~/dev",
            "~/Documents",
            "~/Desktop",
            "~/Downloads",
            "~/Music",
            "~/Movies",
            "~/Pictures",
            "~/Library/Keychains",
            "~/Library/Mail",
            "~/Library/Messages",
            "~/Library/Safari",
            "~/Library/Application Support/Google",
            "~/.ssh",
            "~/.aws",
            "~/.gnupg",
            "~/.config",
            "~/.claude",
            "~/.julius",
            "~/.netrc",
            # found readable by the escape tests (2026-11-25): shell history and start-up files hold exported keys, and
            # the browsers, cookies and app containers hold logins and personal data
            "~/.zsh_history",
            "~/.bash_history",
            "~/.python_history",
            "~/.zshrc",
            "~/.zprofile",
            "~/.zshenv",
            "~/.bashrc",
            "~/.bash_profile",
            "~/.profile",
            "~/.zsh_sessions",
            "~/Library/Cookies",
            "~/Library/Containers",
            "~/Library/Group Containers",
            "~/Library/Accounts",
            "~/Library/Application Support/Firefox",
            "~/Library/Application Support/BraveSoftware",
            "~/Library/Application Support/Microsoft Edge",
            "~/Library/Application Support/Arc",
            "/Library/Audio",
            "/Volumes",
        ]

    def protected_music(self, home: Path) -> tuple[str, ...]:
        return (
            "/Library/Audio",
            "/System",
            "/Library/Application Support/Logic",
            "/Library/Application Support/GarageBand",
            "/Applications",
            f"{home}/Library/Audio",
            f"{home}/Library/Application Support/Logic",
            f"{home}/Library/Application Support/GarageBand",
        )


class Seatbelt(base.Sandbox):
    profile_name = "sandbox.sb"

    def render(
        self,
        writable: Path,
        denied: list[Path],
        interpreter: Path | None,
        area: Path,
        area_siblings: list[Path],
        proxy_port: int | None,
    ) -> str:
        lines = ["(version 1)", "(allow default)", "(deny file-write*)"]
        lines.append(
            f'(allow file-write* (subpath "{writable}") (literal "/dev/null") (literal "/dev/tty") (regex #"^/dev/(fd|tty)"))'
        )
        for full in denied:
            lines.append(f'(deny file-read* (subpath "{full}"))')
        if interpreter is not None:
            lines.append(f'(allow file-read* (subpath "{interpreter}"))')
        lines.append(f'(deny file-read* (regex #"^{re.escape(str(area))}/[^/]+/"))')
        for child in area_siblings:
            lines.append(f'(deny file-read* (subpath "{child}"))')
        lines.append(f'(allow file-read* (subpath "{writable}"))')
        lines.append("(deny network*)")
        if proxy_port:
            lines.append(f'(allow network-outbound (remote ip "localhost:{int(proxy_port)}"))')
        return "\n".join(lines) + "\n"

    def wrap(self, argv: list[str], profile: Path) -> list[str]:
        return ["/usr/bin/sandbox-exec", "-f", str(profile)] + list(argv)

    def system_path(self) -> str:
        return "/usr/bin:/bin:/usr/sbin:/sbin"

    def minimal_path(self) -> str:
        return "/usr/bin:/bin"

    def run_as_path(self, home: Path) -> str:
        return f"{home / '.local' / 'bin'}:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    def shared_root(self) -> Path:
        return Path("/Users/Shared/julius-code")

    def wrappers(self) -> tuple[str, str]:
        return "/usr/local/libexec/julius/code-run", "/usr/local/libexec/julius/code-reap"

    def admin_group(self) -> str:
        return "admin"

    def as_user(self, user: str, program: str, *args: str) -> list[str]:
        return ["/usr/bin/sudo", "-n", "-u", user, program, *args]


class LsofPs(base.Processes):
    def by_cwd_command(self, uid: int) -> list[str]:
        return ["/usr/sbin/lsof", "-nP", "-a", "-u", str(uid), "-d", "cwd", "-Fpn"]

    def with_environment_command(self, uid: int) -> list[str]:
        return ["/bin/ps", "-Eww", "-u", str(uid), "-o", "pid=,command="]


class Mac(base.Platform):
    name = "darwin"

    def __init__(self) -> None:
        self.services = Launchd()
        self.helpers = Clang()
        self.automation = Osascript()
        self.audio = Afconvert()
        self.speech = MlxSpeech()
        self.recognition = MlxWhisper()
        self.memory = MemoryPressure()
        self.secrets = Keychain()
        self.screen = Screencapture()
        self.volumes = Diskutil()
        self.opener = Open()
        self.folders = MacFolders()
        self.sandbox = Seatbelt()
        self.processes = LsofPs()
