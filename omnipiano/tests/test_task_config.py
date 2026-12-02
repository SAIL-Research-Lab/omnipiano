"""Installed CLI and HTTP boundary tests for the task composer."""

from __future__ import annotations

from contextlib import contextmanager
from http import HTTPStatus
import json
from pathlib import Path
import re
import threading
from typing import Iterator
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from omnipiano.cli import main
from omnipiano.task_config import TaskConfigServerError, create_server, static_root


EXAMPLES = Path(__file__).resolve().parents[1] / "experiments" / "examples"


@contextmanager
def running_server(workspace: Path, *, frontend: Path | None = None) -> Iterator[str]:
    try:
        server = create_server(port=0, workspace=workspace, frontend=frontend)
    except TaskConfigServerError as exc:
        if isinstance(exc.__cause__, PermissionError):
            pytest.skip("loopback sockets are disabled by this test sandbox")
        raise
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def _get(url: str) -> tuple[int, bytes, str]:
    with urlopen(url, timeout=5) as response:  # noqa: S310 - loopback test server
        return response.status, response.read(), response.headers["Content-Type"]


def test_packaged_frontend_and_read_only_api(tmp_path: Path) -> None:
    with running_server(tmp_path) as base:
        status, html, content_type = _get(f"{base}/")
        assert status == HTTPStatus.OK
        assert content_type.startswith("text/html")
        assert b"OmniPiano Experiment Composer" in html

        asset = re.search(rb'(?:src|href)="(/assets/[^"]+)"', html)
        assert asset is not None
        asset_status, payload, _ = _get(f"{base}{asset.group(1).decode()}")
        assert asset_status == HTTPStatus.OK
        assert payload

        _, health, _ = _get(f"{base}/api/health")
        assert json.loads(health) == {
            "ok": True,
            "service": "omnipiano-experiments",
        }

        request = Request(
            f"{base}/api/launch",
            data=b'{}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=5)  # noqa: S310 - loopback test server
        assert rejected.value.code == HTTPStatus.METHOD_NOT_ALLOWED
        assert "read-only" in json.loads(rejected.value.read())["error"]


def test_static_server_blocks_path_escape(tmp_path: Path) -> None:
    frontend = tmp_path / "public"
    frontend.mkdir()
    (frontend / "index.html").write_text("public", encoding="utf-8")
    secret = tmp_path / "outside.txt"
    secret.write_text("not public", encoding="utf-8")
    with running_server(tmp_path, frontend=frontend) as base:
        with pytest.raises(HTTPError) as rejected:
            _get(f"{base}/%2e%2e/outside.txt")
        assert rejected.value.code == HTTPStatus.NOT_FOUND


def test_cli_routes_task_config_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    received = {}

    def fake_serve(**kwargs) -> None:
        received.update(kwargs)

    monkeypatch.setattr("omnipiano.task_config.serve", fake_serve)
    result = main(
        [
            "task-config",
            "--port",
            "8123",
            "--workspace",
            str(tmp_path),
            "--no-browser",
        ]
    )

    assert result == 0
    assert received == {
        "port": 8123,
        "workspace": tmp_path,
        "open_browser": False,
    }


def test_cli_direct_config_dry_run_is_side_effect_free(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = main(
        [
            str(EXAMPLES / "standard.json"),
            "--workspace",
            str(tmp_path),
            "--dry-run",
        ]
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert len(payload["runs"]) == 3
    assert payload["runs"][0]["command"][1:3] == [
        "-m",
        "omnipiano.baselines.run_sb3_baseline",
    ]
    assert list(tmp_path.iterdir()) == []


def test_cli_direct_config_launches_through_existing_execution_layer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed = {}

    def fake_launch(bundle, *, dry_run=False):  # noqa: ANN001
        observed["bundle"] = bundle
        observed["dry_run"] = dry_run
        return {"dry_run": False, "runs": [{"state": "running", "pid": 1234}]}

    monkeypatch.setattr(
        "omnipiano.experiments.execution.launch_bundle", fake_launch
    )
    monkeypatch.setattr("omnipiano.cli._ensure_runtime", lambda track: None)
    result = main(
        [
            str(EXAMPLES / "standard.json"),
            "--workspace",
            str(tmp_path),
        ]
    )

    assert result == 0
    assert observed["dry_run"] is False
    assert len(observed["bundle"].runs) == 3
    assert json.loads(capsys.readouterr().out)["runs"][0]["state"] == "running"
    assert (tmp_path / "runs").is_dir()


def test_cli_direct_config_reports_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}", encoding="utf-8")

    assert main([str(invalid), "--dry-run"]) == 2
    assert "invalid experiment configuration" in capsys.readouterr().err


def test_cli_launch_fails_before_writing_when_runtime_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("omnipiano.cli.find_spec", lambda name: None)

    result = main(
        [
            str(EXAMPLES / "standard.json"),
            "--workspace",
            str(tmp_path),
        ]
    )

    assert result == 2
    assert "standard runtime is incomplete" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_compiled_frontend_is_present() -> None:
    root = static_root()
    assert (root / "index.html").is_file()
    assert any((root / "assets").iterdir())


def test_compiled_frontend_does_not_require_dynamic_code_evaluation() -> None:
    """Keep the packaged composer compatible with its strict script CSP."""

    root = static_root()
    scripts = tuple((root / "assets").glob("*.js"))
    assert scripts

    bundle = b"\n".join(script.read_bytes() for script in scripts)
    assert b"Error compiling schema, function code" not in bundle
    assert b"new Function(" not in bundle
    assert b"eval(" not in bundle
