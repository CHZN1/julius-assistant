"""Scoped transcription memory limits and reliable model release (the platform's own; MLX on macOS)."""

from contextlib import AbstractContextManager

from julius import platforms


def recognition_resources(release_model: bool = True) -> AbstractContextManager[None]:
    return platforms.current().recognition.resources(release_model)
