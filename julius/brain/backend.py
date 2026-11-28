"""Shared, lazy backend adapter; importing does not load models or devices."""

import os
import time
from typing import Any

from julius import log, platforms

LLM_BACKEND = os.environ.get(
    "JULIUS_BACKEND", "cloud"
)  # "cloud" (Claude Haiku front end) or "ollama" (local); the old in-process MLX brain was removed 2026-11-28
if LLM_BACKEND == "cloud":
    import julius.config as _cfg

    if (
        _cfg.load_config()["brain"]["mode"] == "local"
    ):  # julius.toml / JULIUS_BRAIN=local turns the cloud brain off
        LLM_BACKEND = "ollama"
        os.environ["JULIUS_MODEL"] = os.environ.get(
            "JULIUS_LOCAL_MODEL", "qwen3:4b-instruct-2507-q4_K_M"
        )
LLM = os.environ.get(
    "JULIUS_MODEL",
    {"ollama": "qwen3:4b-instruct-2507-q4_K_M", "cloud": "claude-haiku-5-5"}.get(LLM_BACKEND, ""),
)
# Used for the turn when the primary Ollama model is missing or cannot be loaded; "" disables it.
OLLAMA_FALLBACK = os.environ.get("JULIUS_FALLBACK_MODEL", "llama3.2:3b")
_ACTIVE_OLLAMA = None
_OFFLINE_LOADED = None
KEEP_ALIVE = "5m"
KEEP_BRAIN_MIN_FREE = float(os.environ.get("JULIUS_KEEP_BRAIN_MIN_FREE", "35"))
_FREE_CACHE = (0.0, 100.0)
_BACKEND_USED = False
_RELEASE_METRICS = {}
_GENERATION_METRICS = {}


def _fallback_applies(exc: Any, model: Any) -> Any:
    """Missing model (404) or a model too large to load (5xx mentioning memory)."""
    if not OLLAMA_FALLBACK or model == OLLAMA_FALLBACK:
        return False
    status = getattr(exc, "status_code", None) or 0
    return status == 404 or (status >= 500 and "memory" in str(exc).lower())


def _ollama_chat(**kwargs) -> Any:
    """ollama.chat on the primary model, falling back to OLLAMA_FALLBACK for this and later turns
    until close_backend() resets it, so the primary is retried at the next model phase."""
    global _ACTIVE_OLLAMA
    import ollama

    model = _ACTIVE_OLLAMA or LLM

    def switch(exc: Any) -> Any:
        global _ACTIVE_OLLAMA
        log.console(
            f"  [brain {model} unavailable ({str(exc)[:80]}); using fallback {OLLAMA_FALLBACK}]",
            flush=True,
        )
        _ACTIVE_OLLAMA = OLLAMA_FALLBACK
        return OLLAMA_FALLBACK

    if not kwargs.get("stream"):
        try:
            return ollama.chat(model=model, **kwargs)
        except ollama.ResponseError as exc:
            if not _fallback_applies(exc, model):
                raise
            return ollama.chat(model=switch(exc), **kwargs)

    def parts():
        use = model
        try:
            it = iter(ollama.chat(model=use, **kwargs))
            first = next(it)
        except ollama.ResponseError as exc:
            if not _fallback_applies(exc, use):
                raise
            use = switch(exc)
            it = iter(ollama.chat(model=use, **kwargs))
            first = next(it)
        yield first
        yield from it

    return parts()


def _offline_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    stream: Any,
    options: dict[str, Any],
) -> Any:
    """Local fallback for the cloud brain: the offline model is loaded only now and released when the API is back."""
    import ollama

    from julius import config

    global _OFFLINE_LOADED
    model = config.load_config()["offline"]["model"]
    _OFFLINE_LOADED = model
    local_tools = [
        t for t in (tools or []) if t["function"]["name"] != "escalate_to_planner"
    ] or None
    return ollama.chat(
        model=model,
        messages=messages,
        tools=local_tools,
        think=False,
        stream=stream,
        keep_alive="2m",
        options={"num_ctx": 4096, **(options or {})},
    )


def release_offline() -> None:
    """Unload the offline model (called when the cloud answers again and on shutdown)."""
    global _OFFLINE_LOADED
    if _OFFLINE_LOADED:
        import ollama

        try:
            ollama.generate(model=_OFFLINE_LOADED, prompt="", keep_alive=0)
        finally:
            _OFFLINE_LOADED = None


def llm_chat(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    think: bool = False,
    stream: bool = False,
    keep_alive: Any = KEEP_ALIVE,
    options: dict[str, Any] | None = None,
) -> Any:
    """Drop-in adapter for the subset of ollama.chat Julius uses (the cloud brain, or Ollama).

    The rest of Julius can keep using:
      response.message.content
      response.message.tool_calls
      for part in response: part.message.content
    """
    global _BACKEND_USED
    _BACKEND_USED = True
    _GENERATION_METRICS.clear()
    if LLM_BACKEND == "cloud":
        from julius.brain import cloud

        return cloud.get_brain(offline=_offline_chat).chat(
            messages, tools=tools, stream=stream, options=options
        )
    if LLM_BACKEND == "ollama":
        defaults = {"num_ctx": 4096}
        if os.environ.get("JULIUS_LLM_BATCH_SIZE"):
            batch = int(os.environ["JULIUS_LLM_BATCH_SIZE"])
            if not 32 <= batch <= 512:
                raise ValueError("JULIUS_LLM_BATCH_SIZE must be between 32 and 512")
            defaults["num_batch"] = batch
        options = {**defaults, **(options or {})}
        return _ollama_chat(
            messages=messages,
            tools=tools,
            think=False,
            stream=stream,
            keep_alive=keep_alive,
            options=options,
        )
    raise RuntimeError(f"Unsupported LLM backend: {LLM_BACKEND}")


def _free_memory_percent() -> Any:
    """System-wide free memory percentage, cached for a few seconds (the platform's own check; memory_pressure on macOS)."""
    global _FREE_CACHE
    now = time.monotonic()
    if now - _FREE_CACHE[0] > 5:
        import subprocess

        try:
            memory = platforms.current().memory
            out = subprocess.check_output(memory.pressure_command(), text=True, timeout=5)
            _FREE_CACHE = (now, float(memory.free_percent(out)))
        except Exception:
            _FREE_CACHE = (now, 0.0)  # unknown pressure: release, as before
    return _FREE_CACHE[1]


def keep_brain_loaded() -> bool:
    """True when the Ollama brain may stay resident across ASR/voice phases.

    Ollama's keep_alive (5m) then unloads it when idle. Idle/sleep and shutdown still call
    close_backend() directly. Falls back to releasing on low free memory. JULIUS_KEEP_BRAIN=0 restores the old
    behaviour.
    """
    if LLM_BACKEND != "ollama" or os.environ.get("JULIUS_KEEP_BRAIN", "1") != "1":
        return False
    return _free_memory_percent() >= KEEP_BRAIN_MIN_FREE


def generation_metrics() -> Any:
    return dict(_GENERATION_METRICS)


def release_metrics() -> Any:
    return dict(_RELEASE_METRICS)


def close_backend() -> None:
    """Release model weights and caches before another model phase starts."""
    global _BACKEND_USED, _ACTIVE_OLLAMA
    if LLM_BACKEND == "cloud":
        release_offline()  # the cloud brain holds no weights; only a loaded offline fallback needs unloading
        _BACKEND_USED = False
        return
    if _BACKEND_USED and LLM_BACKEND == "ollama":
        import ollama

        ollama.generate(model=_ACTIVE_OLLAMA or LLM, prompt="", keep_alive=0)
        _ACTIVE_OLLAMA = None
        _BACKEND_USED = False
        _RELEASE_METRICS.clear()
        _RELEASE_METRICS.update(backend="ollama", released=True)
