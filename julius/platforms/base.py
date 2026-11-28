"""The interfaces of the platform layer. A new platform implements these; macOS is `mac.py`.

Every method returns an argument list (never a shell string) or a plain value, and running it stays with the caller.
The one exception is `Recognition`, which runs the recogniser in process.
"""

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PlatformUnsupported(RuntimeError):
    """This feature has no implementation on this platform yet."""


@dataclass
class Job:
    """A per-user background job, described without any one service manager's vocabulary. `None` leaves a setting out."""

    label: str
    program: list[str]
    cwd: str | None = None
    env: dict[str, str] | None = None
    stdout: str | None = None
    stderr: str | None = None
    at_load: bool | None = None  # start as soon as it is loaded (at login)
    keep_alive: bool | str | None = (
        None  # True: always restart; "after-crash": only after an unclean exit
    )
    throttle_s: int | None = None  # at least this long between restarts
    kind: str | None = None  # "interactive" or "background" (scheduling priority)
    gui_session: bool = False  # only in the logged-in graphical session
    umask: int | None = None
    nice: int | None = None
    calendar: dict[str, int] | None = None  # run at {"month", "day", "hour", "minute"}


class LoginServices(ABC):
    """Per-user background services that start at login (launchd LaunchAgents on macOS)."""

    @abstractmethod
    def domain(self) -> str: ...

    @abstractmethod
    def definition_path(self, label: str) -> Path:
        """Where the service manager looks for this job's definition."""

    @abstractmethod
    def definition(self, job: Job) -> dict[str, Any]:
        """The job in the service manager's own terms (what gets written to `definition_path`)."""

    @abstractmethod
    def encode(self, definition: dict[str, Any]) -> bytes:
        """The definition file's bytes."""

    @abstractmethod
    def default_path(self, python_dir: Path) -> str:
        """PATH for a service: Julius's interpreter first, then the system's tool folders."""

    @abstractmethod
    def load(self, definition: Path) -> list[str]:
        """Load the service described by this file."""

    @abstractmethod
    def unload(self, label: str) -> list[str]: ...

    @abstractmethod
    def enable(self, label: str) -> list[str]: ...

    @abstractmethod
    def disable(self, label: str) -> list[str]: ...

    @abstractmethod
    def describe(self, label: str) -> list[str]:
        """Print the service's state; exit status 0 when it is loaded."""

    @abstractmethod
    def signal(self, label: str, signal: str) -> list[str]: ...

    @abstractmethod
    def restart(self, label: str) -> list[str]:
        """Kill the running process and start it again."""


class NativeHelpers(ABC):
    """Small native helper programs Julius compiles on first use (global hotkeys, camera and Vision)."""

    @abstractmethod
    def compile(
        self,
        source: Path,
        binary: Path,
        frameworks: tuple[str, ...] = (),
        objc: bool = False,
        info_plist: Path | None = None,
    ) -> list[str]: ...


class Automation(ABC):
    """Scripting other apps on this computer (Calendar and Reminders through JavaScript for Automation on macOS)."""

    @abstractmethod
    def run_script(self, script: Path) -> list[str]:
        """Run a script that reads its request on stdin and writes JSON on stdout."""


class AudioConverter(ABC):
    """The converter that ships with the OS, used when ffmpeg isn't installed (afconvert on macOS)."""

    name: str = ""

    @abstractmethod
    def available(self) -> bool:
        """Found on the PATH."""

    @abstractmethod
    def path(self) -> str | None:
        """Its full path: the PATH first, then its usual location."""

    @abstractmethod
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
        """Write integer PCM: container "wav" (little-endian) or "aiff" (big-endian)."""


class Speech(ABC):
    """Which local speech engines this platform runs (MLX on Apple silicon)."""

    @abstractmethod
    def tts_worker(self, native: bool) -> str:
        """The module the speech worker process runs: the native engine when `native`, else the portable one."""

    @abstractmethod
    def worker_python(self, root: Path, native: bool) -> Path:
        """The interpreter of the worker's own environment (each voice engine has its own venv under `root`)."""

    def worker_command(self, root: Path, native: bool) -> list[str]:
        return [str(self.worker_python(root, native)), "-m", self.tts_worker(native)]


class Memory(ABC):
    """How much memory is free, for deciding whether a model may stay loaded. Commands to run, and parsers for
    their output (the parsers raise on output they don't recognise; callers decide what that means)."""

    @abstractmethod
    def pressure_command(self) -> list[str]: ...

    @abstractmethod
    def free_percent(self, output: str) -> int:
        """The system-wide free memory percentage in `pressure_command`'s output."""

    @abstractmethod
    def swap_command(self) -> list[str]: ...

    @abstractmethod
    def swap_mb(self, output: str) -> float:
        """Swap in use, in MB, from `swap_command`'s output."""


class Recognition(ABC):
    """The local speech recogniser (Whisper on MLX on Apple silicon). Unlike the other features this one runs in
    process: it hands back a Whisper-style result (`text`, `language`, `segments`), not a command."""

    def available(self) -> bool:
        return True

    @abstractmethod
    def preload(self) -> None:
        """Import the engine now, so its import cost is paid at start-up rather than on the first utterance."""

    @abstractmethod
    def transcribe(self, audio: Any, model: str, **options: Any) -> dict:
        """One transcription of 16 kHz mono float audio with the given model; options are Whisper's own."""

    @abstractmethod
    def resources(self, release_model: bool = True) -> AbstractContextManager[None]:
        """Memory limits around one recognition, and (when `release_model`) dropping the loaded model after it."""

    @abstractmethod
    def seed(self, value: int) -> None:
        """Seed the engine's sampler, so the temperature fallback decodes the same way every time."""


class Secrets(ABC):
    """The OS secret store (the Keychain on macOS). Julius only reads; storing is a script Roy runs himself."""

    @abstractmethod
    def read_command(self, account: str, service: str) -> list[str]:
        """Prints the secret's value on stdout and exits 0 when it exists; never puts the value in argv."""


class Screen(ABC):
    @abstractmethod
    def capture_command(self, out: Path, window_id: int | None = None) -> list[str]:
        """Write a JPEG of the whole screen (window_id None) or of one window, silently."""


class Volumes(ABC):
    """External drives."""

    @abstractmethod
    def root(self) -> Path:
        """The folder drives are mounted under."""

    @abstractmethod
    def uuid_command(self, mount: str) -> list[str]: ...

    @abstractmethod
    def parse_uuid(self, output: bytes) -> str | None:
        """The volume's UUID (upper case) from `uuid_command`'s output, or None."""


class Opener(ABC):
    def available(self) -> bool:
        return True

    @abstractmethod
    def open_command(self, url: str) -> list[str]:
        """Open a URL or file in the user's default app."""


class Folders(ABC):
    """Where Julius keeps its logs and service files on this OS, and the OS's own private or protected folders."""

    @abstractmethod
    def logs(self) -> Path: ...

    @abstractmethod
    def app_support(self) -> Path:
        """Julius's per-user application data folder (not ~/.julius, which the coding sandbox hides)."""

    @abstractmethod
    def private(self) -> list[str]:
        """Folders that hold personal data, logins or other projects; the coding sandbox denies reading them.
        `~` stands for the home folder. Order matters only for the profile text."""

    @abstractmethod
    def protected_music(self, home: Path) -> tuple[str, ...]:
        """Music-software locations Julius never reads into or writes to (Roy's standing rule)."""


class Sandbox(ABC):
    """Confinement for the coding agent's process (seatbelt on macOS), and running it as another, unprivileged user."""

    profile_name: str

    @abstractmethod
    def render(
        self,
        writable: Path,
        denied: list[Path],
        interpreter: Path | None,
        area: Path,
        area_siblings: list[Path],
        proxy_port: int | None,
    ) -> str:
        """The profile text: write only in `writable`; no reads of `denied`, of other tasks under `area` or of
        `area_siblings` (except `interpreter`, read-only); network only to the local proxy port, or none."""

    @abstractmethod
    def wrap(self, argv: list[str], profile: Path) -> list[str]: ...

    @abstractmethod
    def system_path(self) -> str:
        """PATH with only the system's tool folders."""

    @abstractmethod
    def minimal_path(self) -> str: ...

    @abstractmethod
    def run_as_path(self, home: Path) -> str:
        """PATH for the coding user: its own tools first."""

    @abstractmethod
    def shared_root(self) -> Path:
        """Task folders shared between Roy and the coding user."""

    @abstractmethod
    def wrappers(self) -> tuple[str, str]:
        """(run, reap): the root-owned scripts that start and clean up a task as the coding user."""

    @abstractmethod
    def admin_group(self) -> str: ...

    @abstractmethod
    def as_user(self, user: str, program: str, *args: str) -> list[str]:
        """Run `program` as `user` through the one narrow no-password rule (never a prompt)."""


class Processes(ABC):
    """Finding a user's processes by working folder or by an environment marker."""

    @abstractmethod
    def by_cwd_command(self, uid: int) -> list[str]:
        """Lists (pid, working folder) in lsof -F form: lines "p<pid>" then "n<path>"."""

    @abstractmethod
    def with_environment_command(self, uid: int) -> list[str]:
        """Lists "pid command-and-environment" lines."""


class Platform(ABC):
    name: str
    services: LoginServices
    helpers: NativeHelpers
    automation: Automation
    audio: AudioConverter
    speech: Speech
    recognition: Recognition
    memory: Memory
    secrets: Secrets
    screen: Screen
    volumes: Volumes
    opener: Opener
    folders: Folders
    sandbox: Sandbox
    processes: Processes


class _Missing:
    """Any feature of an unsupported platform: importing works, calling says what's missing."""

    def __init__(self, platform: str, feature: str) -> None:
        self._platform, self._feature = platform, feature
        self.name = ""

    def available(self) -> bool:
        return False

    def path(self) -> None:
        return None

    def __getattr__(self, attr: str):  # type: ignore[no-untyped-def]
        def missing(*a, **k):  # type: ignore[no-untyped-def]
            raise PlatformUnsupported(
                f"{self._feature} is not available on {self._platform} yet (Julius supports macOS)."
            )

        return missing


class PlaceholderFolders(Folders):
    """For an unsupported OS: somewhere to put logs so that importing works. Not a real implementation."""

    def logs(self) -> Path:
        return Path("~/.julius/logs").expanduser()

    def app_support(self) -> Path:
        return Path("~/.julius-data").expanduser()

    def private(self) -> list[str]:
        return []

    def protected_music(self, home: Path) -> tuple[str, ...]:
        return ()


class Unsupported(Platform):
    def __init__(self, name: str) -> None:
        self.name = name
        self.services = _Missing(name, "Login services")  # type: ignore[assignment]
        self.helpers = _Missing(name, "Native helpers")  # type: ignore[assignment]
        self.automation = _Missing(name, "App automation")  # type: ignore[assignment]
        self.audio = _Missing(name, "The system audio converter")  # type: ignore[assignment]
        self.speech = _Missing(name, "Local speech")  # type: ignore[assignment]
        self.recognition = _Missing(name, "Local speech recognition")  # type: ignore[assignment]
        self.memory = _Missing(name, "The memory pressure check")  # type: ignore[assignment]
        self.secrets = _Missing(name, "The secret store")  # type: ignore[assignment]
        self.screen = _Missing(name, "Screen capture")  # type: ignore[assignment]
        self.volumes = _Missing(name, "External drives")  # type: ignore[assignment]
        self.opener = _Missing(name, "Opening files in their app")  # type: ignore[assignment]
        self.folders = PlaceholderFolders()
        self.sandbox = _Missing(name, "The coding sandbox")  # type: ignore[assignment]
        self.processes = _Missing(name, "Process listing")  # type: ignore[assignment]
