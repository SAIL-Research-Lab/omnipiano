"""Installed local task-composer UI for OmniPiano."""

from omnipiano.task_config.server import (
    TaskConfigServerError,
    create_server,
    serve,
    static_root,
)

__all__ = ["TaskConfigServerError", "create_server", "serve", "static_root"]
