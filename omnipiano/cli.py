"""Top-level command line for installed OmniPiano workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from omnipiano._version import __version__


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnipiano",
        description="Configure OmniPiano tasks and run installed workflows.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    composer = commands.add_parser(
        "task-config",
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "task-config":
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
