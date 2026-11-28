"""Stream cancellation releases the reply stream; the removed MLX backend is refused."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import julius.brain.backend as backend


class RemovedBackendTests(unittest.TestCase):
    """The in-process MLX brain was removed (2026-11-28): asking for it fails loudly instead of loading anything."""

    def test_the_old_mlx_backend_is_refused(self):
        with patch.object(backend, "LLM_BACKEND", "mlx"):
            with self.assertRaises(RuntimeError) as e:
                backend.llm_chat(messages=[{"role": "user", "content": "hi"}])
        self.assertIn("Unsupported LLM backend: mlx", str(e.exception))
        self.assertFalse(hasattr(backend, "prepare_backend"))


class StreamCleanupTests(unittest.TestCase):
    def test_actual_reply_stream_closes_on_cancelled_speech_callback(self):
        import contextlib
        import io

        from julius.audio.cancellation import TurnCancelled
        from tests.harness import TurnHarness

        h = TurnHarness()
        closed = []

        def stream():
            try:
                yield SimpleNamespace(message=SimpleNamespace(content="Hello. "))
                yield SimpleNamespace(message=SimpleNamespace(content="Another sentence."))
            finally:
                closed.append(True)

        h.llm_chat = lambda **kwargs: stream()

        def stop(_):
            raise TurnCancelled("stop")

        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(TurnCancelled):
            h.ask("Tell me something.", "", speak_fn=stop)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
