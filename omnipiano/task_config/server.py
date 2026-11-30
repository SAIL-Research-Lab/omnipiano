"""Serve the packaged composer and its read-only catalog API on loopback."""

from __future__ import annotations

from http import HTTPStatus
from http.server import ThreadingHTTPServer
import mimetypes
from pathlib import Path
import threading
from urllib.parse import unquote, urlparse
import webbrowser

from omnipiano.experiments.api import ExperimentService, make_handler


LOOPBACK_HOST = "127.0.0.1"


class TaskConfigServerError(RuntimeError):
    """The installed task composer cannot be started safely."""


class TaskConfigHTTPServer(ThreadingHTTPServer):
    """Threaded loopback server whose request workers never block shutdown."""

    allow_reuse_address = True
    daemon_threads = True


def static_root() -> Path:
    """Return the installed frontend root, failing clearly if it is incomplete."""

    root = Path(__file__).with_name("static")
    index = root / "index.html"
    if not index.is_file():
        raise TaskConfigServerError(
            "the packaged task composer is missing; reinstall OmniPiano from a wheel "
            "that includes the frontend assets"
        )
    return root.resolve()


def _handler(*, service: ExperimentService, frontend: Path):
    api_handler = make_handler(service)

    class Handler(api_handler):
        server_version = "OmniPianoTaskConfig/1"

        def _static_error(self, status: HTTPStatus, message: str) -> None:
            payload = f"{message}\n".encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def _frontend_file(self) -> Path | None:
            parsed = urlparse(self.path)
            relative = unquote(parsed.path).lstrip("/") or "index.html"
            candidate = (frontend / relative).resolve(strict=False)
            try:
                candidate.relative_to(frontend)
            except ValueError:
                return None
            if candidate.is_dir():
                candidate = candidate / "index.html"
            if candidate.is_file():
                return candidate
            # Preserve client-side routes while keeping missing asset requests
            # as real 404s instead of returning HTML to a script tag.
            if not Path(relative).suffix:
                return frontend / "index.html"
            return None

        def _serve_frontend(self) -> None:
            target = self._frontend_file()
            if target is None:
                self._static_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            try:
                payload = target.read_bytes()
            except OSError:
                self._static_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Unable to read asset")
                return
            content_type, _ = mimetypes.guess_type(target.name)
            self.send_response(HTTPStatus.OK.value)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header(
                "Cache-Control",
                "public, max-age=31536000, immutable"
                if target.parent.name == "assets"
                else "no-cache",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
                "style-src 'self' 'unsafe-inline'; script-src 'self'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path.startswith("/api/"):
                if path == "/api/runs":
                    self._json(
                        HTTPStatus.NOT_FOUND,
                        {"ok": False, "error": "the task-config API is read-only"},
                    )
                    return
                super().do_GET()
                return
            self._serve_frontend()

        def do_HEAD(self) -> None:  # noqa: N802
            if urlparse(self.path).path.startswith("/api/"):
                self._json(
                    HTTPStatus.METHOD_NOT_ALLOWED,
                    {"ok": False, "error": "HEAD is not available for API routes"},
                )
                return
            self._serve_frontend()

        def do_POST(self) -> None:  # noqa: N802
            self._json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {
                    "ok": False,
                    "error": (
                        "the task-config API is read-only; download JSON and use the "
                        "experiment CLI for baseline execution"
                    ),
                },
            )

    return Handler


def create_server(
    *,
    port: int = 0,
    workspace: str | Path | None = None,
    allowed_root: str | Path = "runs",
    frontend: str | Path | None = None,
) -> TaskConfigHTTPServer:
    """Create a bound server without entering its request loop."""

    if not 0 <= port <= 65535:
        raise TaskConfigServerError("port must be between 0 and 65535")
    workspace_path = Path(workspace or Path.cwd()).expanduser().resolve()
    service = ExperimentService(workspace=workspace_path, allowed_root=allowed_root)
    frontend_path = Path(frontend).resolve() if frontend is not None else static_root()
    if not (frontend_path / "index.html").is_file():
        raise TaskConfigServerError(f"frontend root has no index.html: {frontend_path}")
    try:
        return TaskConfigHTTPServer(
            (LOOPBACK_HOST, port),
            _handler(service=service, frontend=frontend_path),
        )
    except OSError as exc:
        raise TaskConfigServerError(f"cannot bind the local task composer: {exc}") from exc


def serve(
    *,
    port: int = 0,
    workspace: str | Path | None = None,
    open_browser: bool = True,
) -> None:
    """Run the installed composer until interrupted by the user."""

    server = create_server(
        port=port,
        workspace=workspace,
    )
    url = f"http://{LOOPBACK_HOST}:{server.server_port}/"
    print(f"OmniPiano task composer: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if open_browser:
        browser_thread = threading.Thread(
            target=webbrowser.open,
            args=(url,),
            kwargs={"new": 2},
            name="omnipiano-task-config-browser",
            daemon=True,
        )
        browser_thread.start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = [
    "LOOPBACK_HOST",
    "TaskConfigServerError",
    "create_server",
    "serve",
    "static_root",
]
