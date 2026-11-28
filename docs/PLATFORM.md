# Platform layer

Julius runs on macOS today. Everything that depends on macOS is moving behind one layer, `julius/platforms/`, so a
second platform can be added by writing one implementation rather than editing code all over the tree. The move is
being done in slices, and each slice keeps the Mac behaviour exactly as it was.

```python
from julius import platforms

argv = platforms.current().services.restart("com.julius.assistant")
subprocess.run(argv, capture_output=True, text=True)
```

- `base.py` holds the interfaces. Each feature returns the command to run (an argument list, never a shell string) or
  a plain value, and running it stays with the caller. Callers therefore keep their own runner, which the tests inject,
  and their own subprocess options.
- `mac.py` is the macOS implementation.
- On any other OS, `current()` returns a placeholder:
  - importing still works;
  - `available()` answers False;
  - anything else raises `PlatformUnsupported` naming the feature.

## Behind the layer (slices 1 to 4, 2026-11-28: everything in `julius/`)

| Interface | macOS | Used by |
|---|---|---|
| `services` (login services) | `launchctl` bootstrap, bootout, enable, disable, print, kill, kickstart; slice 4: the job definition (a generic `Job` written as a launchd plist under `~/Library/LaunchAgents`) and the service PATH | `service/service.py` (including the hotkey doctor's job), `service/soak.py`, `service/postsoak.py` |
| `helpers` (compiling the native helpers) | `/usr/bin/clang` with `-framework …` | `service/hotkey.py` (Carbon hotkeys), `agents/vision.py` (camera and Vision helper) |
| `automation` (scripting other apps) | `/usr/bin/osascript -l JavaScript` | `brain/apple.py` (Calendar and Reminders) |
| `audio` (the OS's own converter, when ffmpeg is missing) | `afconvert` | `music/convert.py`, `music/analysis.py` |
| `speech` (which speech worker runs) | the MLX worker, or the portable one | `audio/tts.py` |
| `memory` (slice 3: is there room to keep a model loaded) | `/usr/bin/memory_pressure -Q` and `/usr/sbin/sysctl vm.swapusage`, and parsers for their output | `brain/backend.py` (keep the Ollama brain loaded?), `audio/model_resources.py` |
| `speech.worker_python` / `worker_command` (slice 3) | `.venv-mlx-tts/bin/python -m julius.platforms.mac_speech.worker`, or the portable worker in `.venv-qwen-tts` | `audio/tts.py`, `wake/build_dataset.py` |
| `secrets` (slice 4) | `/usr/bin/security find-generic-password` (Keychain, read only) | `keys.py` |
| `screen` (slice 4) | `/usr/sbin/screencapture` (whole screen or one window, silent, JPEG) | `agents/vision.py` |
| `volumes` (slice 4) | `/Volumes`, `diskutil info -plist` and its VolumeUUID | `music/library.py`, `music/convert.py` |
| `opener` (slice 4) | `open URL`; elsewhere the browser module, as before | `ui_bridge/panel_emit.py` |
| `folders` (slice 4) | `~/Library/Logs/Julius`, `~/Library/Application Support/Julius`, the 39 private folders the coding sandbox hides, and the protected music-software folders | `log.py`, `service/*`, `agents/code_agent.py`, `music/policy.py` |
| `sandbox` (slice 4) | the seatbelt profile text and `sandbox-exec -f`, the system PATHs, the shared task folder, the root-owned `code-run`/`code-reap` wrappers through `sudo -n -u`, the admin group | `agents/code_agent.py` |
| `processes` (slice 4) | `lsof` by working folder, `ps -E` by environment marker | `agents/code_agent.py` (cleaning up what a task left running) |
| `recognition` (slice 2: speech recognition, in process) | mlx-whisper, with MLX's cache and memory limits and model release around each run, and its sampler seed | `runtime/asr.py`, `wake/stream.py`, `audio/asr_resources.py` (and through it `runtime/handlers.py`) |

The Mac speech worker itself (Qwen3-TTS on MLX, its own process) now lives in the layer as
`julius/platforms/mac_speech/` (`worker.py`, `voice_support.py`), moved from `julius/audio/` with only its import line
changed. Another platform supplies its own worker module that speaks the same stdin/stdout lines.

`recognition` is the one feature that runs something itself rather than handing back a command: Whisper runs inside
Julius's process, so the interface is `transcribe(audio, model, **options)`, `resources(release_model)`, `seed(n)` and
`preload()`.

How this is checked:
- `tests/test_platform.py` pins every Mac command, argument for argument, copied from the callers before the move.
- Its `Boundary` test fails if `launchctl`, `afconvert`, `/usr/bin/osascript`, `/usr/bin/clang` or `-framework` shows
  up as a string anywhere in `julius/` outside the layer.
- Since slice 4 the `Boundary` test allows **nothing** Mac-only in `julius/` outside the layer: no macOS path
  (`/usr/bin/…`, `/usr/sbin/…`, `/bin/…`, `/Library`, `/System`, `/Applications`, `/Users/`, `/Volumes`,
  `/opt/homebrew`, `~/Library`), no Mac tool name, no command list starting with one (`open`, `say`, `security`…), no
  `sys.platform` check, and no import of `mlx*`, `plistlib`, `AppKit`, `Foundation`, `Quartz` or `objc`. Docstrings
  and comments may still mention them. A second test runs the same rules on a planted file and expects 7 problems,
  so the check can fail; on the code from before slice 4 it finds 59.
- Before each commit, the old modules (from git) and the new ones were run side by side with recording fakes:
  - slice 1: all 73 traced commands and results identical (every convert format, rate and depth, plus the service,
    soak, hotkey, Vision, Apple and analysis paths);
  - slice 2: all 342 calls reaching mlx-whisper and mlx.core identical, across 36 combinations of language, resident
    model, hint and wake/request, plus the early load, the wake check's seed and decode, and the resource limits kept,
    released and released after an error. A deliberately changed memory limit in a copy was caught;
  - slice 4: every rewired call site, old against new: 71 records, identical once each copy's own folder and the
    random temp-folder names are named. That covers 4 sandbox profiles (byte for byte), 6 plist files, the sandbox
    and run-as commands and the refusal of an unwrapped command, process clean-up, the Keychain read, both
    screenshots, the drive UUID, the opener, the service status line and the music protection checks. A one-line
    change to the sandbox profile in a copy was caught. The real escape tests then ran as the coding user (42 tests,
    `JULIUS_TEST_RUN_AS=julius-code`, none skipped);
  - slice 3: the brain backend's calls to Ollama, the cloud brain and the memory check were identical in 7 scenarios
    (cloud with its offline fallback, local mode, Ollama, the llama3.2 fallback after a missing model, batch size, no
    fallback, another model: 60 calls); the worker launch and memory checks were identical (11 calls) once the copy's
    own folder and the worker's new module name are named.

## Still Mac-only, outside `julius/`

- **The native helper sources:** `hotkeyd/hotkeyd.c` (Carbon hotkeys) and `visiond/visiond.m` (AVFoundation and
  Vision). The layer compiles them; another platform needs its own helpers that speak the same stdin/stdout lines.
- **The orb app** (Swift shell, julius-orb repository).
- **Scripts and research tools:** `scripts/jkey` (stores a Keychain item; Roy runs it himself), the `evals/`
  wake, ASR and audio regressions (call mlx-whisper directly), and the `.venv-mlx-tts` voice environment.
- **Policy data that stays where it is on purpose:** the coding agent's deny list of tools (`Bash(osascript:*)`,
  `Bash(open:*)`, `Bash(launchctl:*)`…) and the bundle file types (`.app`, `.logicx`, `.component`…) treated as
  single files. Denying or protecting more on another OS is harmless.

## Removed

- **The old MLX brain** (2026-11-28, Roy's decision): the `mlx` and `mlx-conversation-test` profiles,
  `JULIUS_BACKEND=mlx`, its two smoke scripts and `diagnostics/bench_mlx.py`. The local brain is Ollama over HTTP,
  which is not Mac-only.
- **mlx-lm:** dropped from `requirements-cloud.txt` but still installed in the service environment
  (`~/.julius/env-service`, 0.31.3), left there on purpose. Checked 2026-11-28: nothing in this repository imports it,
  nothing installed there requires it, and the voice environment (`.venv-mlx-tts`) doesn't have it. In mlx-audio only
  the speech-to-speech pipeline and two speech-recognition models import it, not the Qwen3-TTS voice Julius uses.

The Windows and Linux plan for each interface is in the private julius-orb repository (`docs/CROSS_PLATFORM_PLAN.md`).
