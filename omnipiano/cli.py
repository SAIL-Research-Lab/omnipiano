"""Top-level command line for installed OmniPiano workflows."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from typing import Sequence

from omnipiano._version import __version__


TASK_CONFIG_COMMAND = "task-config"

_RUNTIME_MODULES = {
    "standard": ("stable_baselines3", "sb3_contrib"),
    "robust": ("torch", "torchrl", "tensordict"),
    "safety": ("omnisafe",),
    "marl": ("ray",),
}


class RuntimeProfileError(RuntimeError):
    """The selected training track is not installed in this interpreter."""


def _ensure_runtime(track: str) -> None:
    """Fail before creating runs when an optional backend is not installed."""

    missing = [name for name in _RUNTIME_MODULES[track] if find_spec(name) is None]
    if not missing:
        return
    if track == "robust":
        remedy = 'install the matching profile with `pip install "omnipiano[torchrl]"`'
    elif track == "marl":
        remedy = 'install the matching profile with `pip install "omnipiano[marl]"`'
    elif track == "safety":
        remedy = "install the pinned Safety profile documented in omnipiano/safety/QUICKSTART.md"
    elif track == "standard":
        remedy = 'install the matching profile with `pip install "omnipiano[standard]"`'
    else:
        remedy = "reinstall OmniPiano with its matching runtime profile"
    raise RuntimeProfileError(
        f"the {track} runtime is incomplete (missing: {', '.join(missing)}); {remedy}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnipiano",
        usage="omnipiano task-config [OPTIONS] | omnipiano CONFIG.json [OPTIONS]",
        description="Configure OmniPiano tasks or launch an exported baseline JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  omnipiano task-config
  omnipiano experiment.json --dry-run
  omnipiano experiment.json""",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    composer = commands.add_parser(
        TASK_CONFIG_COMMAND,
        help="open the installed local task-composer UI",
    )
    composer.add_argument(
        "--port",
        type=int,
        default=0,
        help="loopback port; defaults to an available ephemeral port",
    )
    composer.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="workspace used to resolve local paths (default: current directory)",
    )
    composer.add_argument(
        "--no-browser",
        action="store_true",
        help="print the URL without opening a browser",
    )
    return parser


def _experiment_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnipiano",
        description=(
            "Validate, materialize, and launch every seed in an exported "
            "OmniPiano baseline configuration."
        ),
    )
    parser.add_argument("config", type=Path, help="schema-v3 experiment JSON")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="working directory and base for relative output paths",
    )
    parser.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="optional directory that must contain every output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and show exact commands without writing or launching",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="print compact machine-readable JSON",
    )
    return parser


def _run_experiment(argv: Sequence[str]) -> int:
    """Run one exported baseline document through the existing control plane."""

    from omnipiano.experiments.adapters import AdapterError
    from omnipiano.experiments.catalog import CapabilityError
    from omnipiano.experiments.compiler import bind_plan
    from omnipiano.experiments.execution import (
        ExecutionError,
        launch_bundle,
        materialize_bundle,
    )
    from omnipiano.experiments.schema import (
        ExperimentValidationError,
        load_request,
    )

    args = _experiment_parser().parse_args(argv)
    try:
        request = load_request(args.config)
        if not args.dry_run:
            _ensure_runtime(request.design.type)
        materialized = materialize_bundle(
            bind_plan(request),
            workspace=args.workspace,
            allowed_root=args.allowed_root,
            dry_run=args.dry_run,
        )
        payload = launch_bundle(materialized, dry_run=args.dry_run)
    except (
        ExperimentValidationError,
        CapabilityError,
        AdapterError,
        ExecutionError,
        RuntimeProfileError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(
        json.dumps(
            payload,
            indent=None if args.compact else 2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if (
        raw_argv
        and not raw_argv[0].startswith("-")
        and raw_argv[0] != TASK_CONFIG_COMMAND
    ):
        return _run_experiment(raw_argv)

    args = _parser().parse_args(raw_argv)
    if args.command == TASK_CONFIG_COMMAND:
        from omnipiano.task_config import TaskConfigServerError, serve

        try:
            serve(
                port=args.port,
                workspace=args.workspace,
                open_browser=not args.no_browser,
            )
        except TaskConfigServerError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    return 2  # pragma: no cover - argparse rejects unknown commands


if __name__ == "__main__":
    raise SystemExit(main())
