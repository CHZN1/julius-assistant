"""UI write channel: the one way the orb app talks TO Julius (the event feed on 8765 stays read-only). Documented in docs/UI_CHANNEL.md.

A tiny HTTP server on 127.0.0.1 (default port 8775), JSON in, JSON out, no third-party packages.
  POST /v1/typed   {"text": "..."}                  text typed in the orb; goes through the same pipeline as speech
  POST /v1/drop    {"paths": ["/abs/path", ...]}    files dropped on the orb; staged only (see julius_dropstage.py), nothing runs
  POST /v1/photo   raw JPEG bytes (Content-Type image/jpeg)  a photo the orb's camera window took; held in memory only (see julius/art/camera.py)
  POST /v1/camera  {"event": "opened"|"closed"|"denied"}     what happened to the orb's camera window
  GET  /v1/sprite                                   the sprite being edited, as layers for the editor window (palette, cells, edits)
  POST /v1/sprite  {"id": "...", "edits": {layer: {"x,y": palette index or -1}}}   pixel edits from the editor window, palette-locked
  POST /v1/typed/edit    {"id": "...", "text": "..."}   change a typed message that has not been picked up yet (409 when too late)
  POST /v1/typed/cancel  {"id": "..."}                  cancel it
  POST /v1/conversation {"action": "switch" | "new" | "rename" | "pin" | "move" | "delete" | "restore" | "trash" | "search" | "list" | "forget_note", ...}
                         the conversations sidebar: the same actions as the voice commands (delete only after the sidebar's own confirm sheet);
  POST /v1/sprite/edit  {"id": "...", "ops": ["bigger beard", ...]}   the sprite card's buttons: applied and rendered at once, the new picture back;
                   no turn, no transcript, no speech, no model (its own rate limit, so fast clicking is fine)
  GET  /v1/ping                                     authenticated liveness check

Safety, in the order the checks run:
  1. binds 127.0.0.1 only; Host must be 127.0.0.1/localhost with this port (DNS rebinding)
  2. any Origin header is refused: the native app sends none, a web page always does
  3. Authorization: Bearer <per-install token> (~/.julius/ui_token, created with mode 0600), constant-time compare
  4. rate limit, 20 per 10 s; requests with a bad token have their own 20 per 10 s, so guessing is slow but can't lock the app out
  (and at most 32 connections at once, each closed after 15 s: julius/ui_bridge/connguard.py)
  5. body at most 16 KiB, Content-Type application/json, valid JSON object (a photo: at most 4 MiB, Content-Type image/jpeg, JPEG magic bytes)
  6. endpoint validation: typed text 1..2000 chars and never a slash command (/quit and /stop are keyboard commands, not UI commands); at most 50 paths, strings only
Every request is appended to ~/.julius/ui_audit.log as one JSON line (time, endpoint, status, sizes; never the token and never the typed text)."""

import collections
import hmac
import http.server
import json
import os
import re
import secrets
import socketserver
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from julius import log
from julius.ui_bridge.connguard import GuardedServerMixin, StrictRequestLine

HOST = "127.0.0.1"
DEFAULT_PORT = 8775
MAX_BODY = 16 * 1024
CARD_RATE_N = 120  # card button edits per RATE_S seconds
MAX_SPRITE_BODY = 1_000_000  # pixel edits of a 64x64 sprite, all layers, with room
MAX_PHOTO = 4 * 1024 * 1024  # one camera frame as JPEG (1280x720 is about 150 KB)
CAMERA_EVENTS = ("opened", "closed", "denied")
MAX_TEXT = 2000
MAX_PATHS = 50
MAX_PATH_LEN = 4096
RATE_N, RATE_S = 20, 10.0
HOME = (
    Path(os.environ.get("JULIUS_STATE_DIR") or Path.home() / ".julius").expanduser()
)  # the token and audit log live with the rest of the state (tests point it at a throwaway folder)


class TypedText(str):
    """A typed line that came from the UI (so the reply can be text-only when ui.typed_reply = text)."""

    from_ui = True


def ensure_token(path: Path | None = None) -> str:
    """Read the per-install token, creating it (mode 0600) on first use. A token file that others could read is tightened first."""
    path = Path(path or HOME / "ui_token")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
    elif path.stat().st_mode & 0o077:
        os.chmod(path, 0o600)
    token = path.read_text().strip()
    if len(token) < 20:
        raise ValueError(f"{path} is too short to be a token; delete it to have a new one made")
    return token


class _Limiter:
    def __init__(
        self, n: int = RATE_N, seconds: int | float = RATE_S, clock: Callable = time.monotonic
    ) -> None:
        self.n, self.seconds, self.clock = n, seconds, clock
        self.hits = collections.deque()
        self.lock = threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            now = self.clock()
            while self.hits and now - self.hits[0] > self.seconds:
                self.hits.popleft()
            if len(self.hits) >= self.n:
                return False
            self.hits.append(now)
            return True


class Refused(Exception):
    def __init__(self, status: Any, why: Any) -> None:
        super().__init__(why)
        self.status, self.why = status, why


def validate_typed(body: Any) -> Any:
    text = body.get("text")
    if not isinstance(text, str):
        raise Refused(400, "text must be a string")
    text = " ".join(
        text.replace("\r", "\n").split()
    )  # newlines and runs of spaces become single spaces
    if not text:
        raise Refused(400, "text is empty")
    if len(text) > MAX_TEXT:
        raise Refused(413, f"text is longer than {MAX_TEXT} characters")
    if text.startswith("/"):
        raise Refused(400, "slash commands cannot be sent from the UI")
    if any(ord(c) < 32 for c in text):
        raise Refused(400, "control characters are not allowed")
    return text


def validate_paths(body: Any) -> Any:
    paths = body.get("paths")
    if not isinstance(paths, list) or not paths:
        raise Refused(400, "paths must be a non-empty list")
    if len(paths) > MAX_PATHS:
        raise Refused(413, f"at most {MAX_PATHS} paths")
    out = []
    for p in paths:
        if not isinstance(p, str) or not p or len(p) > MAX_PATH_LEN or "\x00" in p:
            raise Refused(400, "each path must be a string")
        if not p.startswith("/"):
            raise Refused(400, "paths must be absolute")
        out.append(p)
    return out


class Channel:
    """handlers: {"typed": fn(text) -> dict, "drop": fn(paths) -> dict}. Handlers get validated input only."""

    def __init__(
        self,
        token: str,
        handlers: dict[str, Callable],
        audit_path: Path | None = None,
        port: int = DEFAULT_PORT,
        limiter: _Limiter | None = None,
    ) -> None:
        self.token, self.handlers, self.port = token, handlers, port
        self.audit_path = Path(audit_path) if audit_path else HOME / "ui_audit.log"
        self.limiter = limiter or _Limiter()
        self.fail_limiter = (
            _Limiter()
        )  # bad tokens get their own budget, so they slow guessing without locking out the app
        self.deadline_s = 15.0  # a connection still open after this is closed (connguard)
        self.card_limiter = _Limiter(
            CARD_RATE_N, RATE_S
        )  # card button edits are tiny and local: a bigger budget
        self.httpd = None
        self._audit_lock = threading.Lock()

    def audit(self, endpoint: Any, status: Any, **fields) -> None:
        row = {"t": round(time.time(), 3), "endpoint": endpoint, "status": status, **fields}
        try:
            with self._audit_lock:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                new = not self.audit_path.exists()
                with self.audit_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if new:
                    os.chmod(self.audit_path, 0o600)
        except OSError:
            pass

    def handle(self, method: Any, path: Any, headers: Any, body_reader: Any) -> Any:
        """Returns (status, dict). Raises nothing; every refusal is a Refused turned into a response by the caller."""
        card = method == "POST" and str(path).split("?")[0] == "/v1/sprite/edit"
        self._authenticate(headers, self.card_limiter if card else self.limiter)
        if card:
            body = self._read_json(headers, body_reader)
            res = self._handler("sprite_ops", "sprites are not available")(
                str(body.get("id") or ""), body.get("ops")
            )
            if not res.get("ok"):
                raise Refused(400, str(res.get("error") or "refused"))
            return 200, res
        if method == "GET" and path == "/v1/ping":
            return 200, {"ok": True}
        route = path.split("?")[0]
        if route == "/v1/sprite" and method == "GET":
            res = self._handler("sprite_get", "sprites are not available")()
            if res is None:
                raise Refused(404, "no sprite is open")
            self.audit("sprite_get", 200)
            return 200, {"ok": True, "sprite": res}
        if route == "/v1/sprite" and method == "POST":
            body = self._read_json(headers, body_reader, MAX_SPRITE_BODY)
            ok, why = self._handler("sprite_post", "sprites are not available")(
                body.get("edits"), str(body.get("id") or "")
            )
            if not ok:
                raise Refused(400, why)
            self.audit("sprite_post", 200)
            return 200, {"ok": True}
        if method == "POST" and route == "/v1/conversation":
            body = self._read_json(headers, body_reader)
            action = str(body.get("action") or "")
            if not re.fullmatch(r"[a-z_]{2,20}", action):
                raise Refused(400, "bad action")
            res = self._handler("conversation", "conversations are not available")(body)
            if not res.get("ok"):
                raise Refused(400, str(res.get("error") or "refused"))
            self.audit("conversation", 200, action=action)  # never titles or search words
            return 200, res
        if method == "POST" and route == "/v1/photo":
            data = self._read_photo(headers, body_reader)
            res = self._handler("photo", "photos are not available")(data, "auto=1" in path)
            self.audit("photo", 200, bytes=len(data))
            return 200, {"ok": True, **(res or {})}
        if method == "POST" and route in ("/v1/typed/cancel", "/v1/typed/edit"):
            body = self._read_json(headers, body_reader)
            tid = str(body.get("id") or "")
            if not re.fullmatch(r"[0-9a-f]{8}", tid):
                raise Refused(400, "bad id")
            text = None
            if route == "/v1/typed/edit":
                text = validate_typed(body)
            res = self._handler("typed_change", "typing is not available")(tid, text)
            if not res.get("ok"):
                raise Refused(409, str(res.get("error") or "too late"))
            self.audit("typed_change", 200, cancel=text is None)
            return 200, res
        if method != "POST" or path not in ("/v1/typed", "/v1/drop", "/v1/camera"):
            raise Refused(404, "no such endpoint")
        body = self._read_json(headers, body_reader)
        if path == "/v1/camera":
            event = body.get("event")
            if event not in CAMERA_EVENTS:
                raise Refused(400, "unknown camera event")
            res = self._handler("camera", "the camera is not available")(event)
            self.audit("camera", 200, event=event)
            return 200, {"ok": True, **(res or {})}
        if path == "/v1/typed":
            text = validate_typed(body)
            log.event("ui_typed", stage="received", chars=len(text))  # never the text itself
            res = self._handler("typed", "typing is not available")(text)
            self.audit("typed", 200, chars=len(text))
        else:
            paths = validate_paths(body)
            res = self._handler("drop", "drops are not available")(paths)
            self.audit("drop", 200, paths=len(paths))
        return 200, {"ok": True, **(res or {})}

    def _authenticate(self, headers: Any, limiter: Any = None) -> None:
        """Local host, no browser Origin, the right bearer token, and under the rate limit. Requests with a bad token
        count against their own limit, so a program guessing tokens is slowed down without locking the orb app out."""
        host = (headers.get("Host") or "").lower()
        if host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            raise Refused(403, "bad Host")
        if headers.get("Origin") is not None:
            raise Refused(403, "Origin not allowed")
        auth = headers.get("Authorization") or ""
        if not (
            auth.startswith("Bearer ")
            and hmac.compare_digest(auth[7:].strip().encode(), self.token.encode())
        ):
            if not self.fail_limiter.allow():
                raise Refused(429, "slow down")
            raise Refused(401, "bad token")
        if not (limiter or self.limiter).allow():
            raise Refused(429, "slow down")

    @staticmethod
    def _read_body(body_reader: Any, length: int) -> bytes:
        """The body, or 408 when the client sends less than its Content-Length and stalls (found by fuzzing: was a 500)."""
        try:
            return body_reader(length)
        except OSError:
            raise Refused(408, "the body did not arrive in time") from None

    @staticmethod
    def _read_photo(headers: Any, body_reader: Any) -> bytes:
        if (headers.get("Content-Type") or "").split(";")[0].strip().lower() != "image/jpeg":
            raise Refused(415, "Content-Type must be image/jpeg")
        try:
            length = int(headers.get("Content-Length") or "")
        except ValueError:
            raise Refused(411, "Content-Length required") from None
        if length < 4 or length > MAX_PHOTO:
            raise Refused(413, "photo too large")
        data = Channel._read_body(body_reader, length)
        if data[:2] != b"\xff\xd8":
            raise Refused(400, "not a JPEG")
        return data

    @staticmethod
    def _read_json(headers: Any, body_reader: Any, limit: int = 0) -> dict:
        if (headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            raise Refused(415, "Content-Type must be application/json")
        try:
            length = int(headers.get("Content-Length") or "")
        except ValueError:
            raise Refused(411, "Content-Length required") from None
        if length < 0 or length > (limit or MAX_BODY):
            raise Refused(413, "body too large")
        raw = Channel._read_body(body_reader, length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (
            ValueError,
            UnicodeDecodeError,
            RecursionError,
        ):  # RecursionError: "[[[[..." nested past Python's limit
            raise Refused(400, "body is not JSON") from None
        if not isinstance(body, dict):
            raise Refused(400, "body must be an object")
        return body

    def _handler(self, name: str, unavailable: Any) -> Any:
        handler = self.handlers.get(name)
        if handler is None:
            raise Refused(503, unavailable)
        return handler

    def start(self) -> "Channel":
        chan = self

        class H(StrictRequestLine, http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"
            server_version = "Julius"
            timeout = 5  # a client that stalls mid-request is dropped

            def log_message(self, *a) -> None:
                pass

            def _go(self, method: Any) -> None:
                try:
                    status, out = chan.handle(method, self.path, self.headers, self.rfile.read)
                except Refused as r:
                    status, out = r.status, {"ok": False, "error": r.why}
                    log.event(
                        "ui_request_refused",
                        endpoint=self.path.split("?")[0][:40],
                        status=status,
                        why=r.why,
                    )
                    chan.audit(self.path.split("?")[0][:40], status, why=r.why)
                except (
                    Exception
                ) as e:  # a handler bug must not take the server down or leak internals
                    status, out = 500, {"ok": False, "error": "internal error"}
                    log.event(
                        "ui_request_failed",
                        endpoint=self.path.split("?")[0][:40],
                        error=type(e).__name__,
                    )
                    chan.audit(self.path.split("?")[0][:40], 500, why=type(e).__name__)
                data = json.dumps(out).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the client went away (or the guard closed it at its deadline)
                    pass

            def do_GET(self) -> None:
                self._go("GET")

            def do_POST(self) -> None:
                self._go("POST")

            def do_PUT(self) -> None:
                self._go("PUT")

            def do_DELETE(self) -> None:
                self._go("DELETE")

            def do_PATCH(self) -> None:
                self._go("PATCH")

            def do_OPTIONS(self) -> None:
                self._go("OPTIONS")  # no CORS: a browser preflight gets a refusal

        class S(GuardedServerMixin, socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # a dropped connection is not worth a traceback; handler errors are logged in _go

        self.httpd = S((HOST, self.port), H)
        self.httpd.deadline_s = self.deadline_s
        self.port = self.httpd.server_address[1]
        self.httpd.timeout = 5
        threading.Thread(target=self.httpd.serve_forever, daemon=True, name="ui-channel").start()
        return self

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None


def start_from_config(
    cfg: dict[str, bool | int],
    handlers: dict[Any, Any],
    token_path: Path | None = None,
    audit_path: Path | None = None,
) -> Any:
    """cfg is the [ui] table. Returns the running Channel, or None when disabled or the port is taken (Julius never fails to start over the UI channel)."""
    if not (cfg or {}).get("enabled", True):
        return None
    try:
        ch = Channel(
            ensure_token(token_path),
            handlers,
            audit_path,
            int((cfg or {}).get("port", DEFAULT_PORT)),
        )
        return ch.start()
    except (OSError, ValueError):
        return None
