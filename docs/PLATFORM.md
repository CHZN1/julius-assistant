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

## Behind the layer (slices 1 to 3, 2026-11-28)

| Interface | macOS | Used by |
|---|---|---|
| `services` (login services) | `launchctl` bootstrap, bootout, enable, disable, print, kill, kickstart | `service/service.py`, `service/soak.py`, `service/postsoak.py` |
| `helpers` (compiling the native helpers) | `/usr/bin/clang` with `-framework …` | `service/hotkey.py` (Carbon hotkeys), `agents/vision.py` (camera and Vision helper) |
| `automation` (scripting other apps) | `/usr/bin/osascript -l JavaScript` | `brain/apple.py` (Calendar and Reminders) |
| `audio` (the OS's own converter, when ffmpeg is missing) | `afconvert` | `music/convert.py`, `music/analysis.py` |
| `speech` (which speech worker runs) | the MLX worker, or the portable one | `audio/tts.py` |
| `memory` (slice 3: is there room to keep a model loaded) | `/usr/bin/memory_pressure -Q` and `/usr/sbin/sysctl vm.swapusage`, and parsers for their output | `brain/backend.py` (keep the Ollama brain loaded?), `audio/model_resources.py` |
| `speech.worker_python` / `worker_command` (slice 3) | `.venv-mlx-tts/bin/python -m julius.platforms.mac_speech.worker`, or the portable worker in `.venv-qwen-tts` | `audio/tts.py`, `wake/build_dataset.py` |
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
- A second Boundary test fails if `mlx`, `mlx_whisper`, `mlx_lm` or `mlx_audio` is imported in `julius/` outside the
  layer. Since slice 3 there are no exceptions left.
- Before each commit, the old modules (from git) and the new ones were run side by side with recording fakes:
  - slice 1: all 73 traced commands and results identical (every convert format, rate and depth, plus the service,
    soak, hotkey, Vision, Apple and analysis paths);
  - slice 2: all 342 calls reaching mlx-whisper and mlx.core identical, across 36 combinations of language, resident
    model, hint and wake/request, plus the early load, the wake check's seed and decode, and the resource limits kept,
    released and released after an error. A deliberately changed memory limit in a copy was caught;
  - slice 3: the brain backend's calls to Ollama, the cloud brain and the memory check were identical in 7 scenarios
    (cloud with its offline fallback, local mode, Ollama, the llama3.2 fallback after a missing model, batch size, no
    fallback, another model: 60 calls); the worker launch and memory checks were identical (11 calls) once the copy's
    own folder and the worker's new module name are named.

## Not behind it yet (next slices)

- **The old MLX brain was removed** (2026-11-28, Roy's decision): the `mlx` and `mlx-conversation-test` profiles,
  `JULIUS_BACKEND=mlx` and its two smoke scripts. The local brain is Ollama over HTTP, which is not Mac-only.
  `diagnostics/bench_mlx.py` (a benchmark of that brain) no longer runs and is waiting for Roy's yes to delete.
- The research scripts in `evals/` (wake, ASR and audio regressions) call mlx-whisper directly. They are Mac
  measurement tools and stay as they are.
- **Other Mac commands:**
  - `/usr/bin/sandbox-exec` (`agents/code_agent.py`): the seatbelt profile. Another OS needs its own sandbox, and
    the escape tests come with it.
  - `/usr/bin/security` (`keys.py`): Keychain.
  - `/usr/sbin/screencapture` (`agents/vision.py`).
  - `diskutil` (`music/library.py`).
  - `open` (`ui_bridge/panel_emit.py`).
- **The helper sources themselves:** `hotkeyd/hotkeyd.c` (Carbon) and `visiond/visiond.m` (AVFoundation and
  Vision). Another platform needs its own helpers that speak the same stdin/stdout protocol.
- **The orb app's Swift shell bridges** (in the orb app repository).
- **Paths:** `~/Library/LaunchAgents` and `~/Library/Logs/Julius` are still written in the service modules.
