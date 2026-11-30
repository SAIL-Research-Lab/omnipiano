"""Load and construct environments exported by the task composer.

Exported workspace packages deliberately contain no simulator implementation.
They carry a versioned task specification plus a tiny adapter into this module,
so validation and construction behavior stays consistent across exports.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


ENVIRONMENT_BUNDLE_SCHEMA_VERSION = 1
ENVIRONMENT_BUNDLE_FORMAT = "omnipiano.environment"
TRACK_APIS = {
    "standard": "gymnasium",
    "robust": "gymnasium",
    "safety": "gymnasium",
    "marl": "pettingzoo_parallel",
}
_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,63}$")
_PACKAGE = re.compile(r"^[a-z_][a-z0-9_]*$")


class EnvironmentBundleError(ValueError):
    """An exported environment bundle is malformed or has been modified."""


def _reject_constant(value: str) -> Any:
    raise EnvironmentBundleError(f"non-finite JSON number is not allowed: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EnvironmentBundleError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _read_json(path: str | Path, *, label: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        value = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except EnvironmentBundleError:
        raise
    except FileNotFoundError as exc:
        raise EnvironmentBundleError(f"{label} not found: {source}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise EnvironmentBundleError(f"cannot read {label} {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise EnvironmentBundleError(f"{label} must contain a JSON object")
    return value


def _require_keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    label: str,
) -> None:
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - required - optional)
    if missing:
        raise EnvironmentBundleError(f"{label} is missing fields: {missing}")
    if unknown:
        raise EnvironmentBundleError(f"{label} has unknown fields: {unknown}")


def _registered_ids(track: str) -> set[str]:
    from omnipiano.experiments.environments import environment_catalog

    return {
        item["id"] for item in environment_catalog(track)["environments"]
    }


def validate_environment_spec(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and detach one schema-v1 exported environment specification."""

    if not isinstance(value, Mapping):
        raise EnvironmentBundleError("environment specification must be an object")
    document = deepcopy(dict(value))
    _require_keys(
        document,
        required={"schema_version", "format", "name", "track", "api", "task"},
        optional={"runtime"},
        label="environment specification",
    )
    if document["schema_version"] != ENVIRONMENT_BUNDLE_SCHEMA_VERSION:
        raise EnvironmentBundleError(
            "unsupported environment schema_version "
            f"{document['schema_version']!r}; expected {ENVIRONMENT_BUNDLE_SCHEMA_VERSION}"
        )
    if document["format"] != ENVIRONMENT_BUNDLE_FORMAT:
        raise EnvironmentBundleError(
            f"environment format must be {ENVIRONMENT_BUNDLE_FORMAT!r}"
        )
    if not isinstance(document["name"], str) or not _NAME.fullmatch(document["name"]):
        raise EnvironmentBundleError(
            "environment name must be a lowercase Python identifier of at most 64 characters"
        )
    track = document["track"]
    if track not in TRACK_APIS:
        raise EnvironmentBundleError(
            f"unknown environment track {track!r}; available: {', '.join(TRACK_APIS)}"
        )
    if document["api"] != TRACK_APIS[track]:
        raise EnvironmentBundleError(
            f"track {track!r} requires api {TRACK_APIS[track]!r}"
        )
    task = document["task"]
    if not isinstance(task, Mapping):
        raise EnvironmentBundleError("environment task must be an object")

    if track == "marl":
        _require_keys(task, required={"source", "spec"}, label="environment task")
        if task["source"] != "custom" or not isinstance(task["spec"], Mapping):
            raise EnvironmentBundleError(
                "Multi-Agent RL bundles require task.source='custom' and an object task.spec"
            )
        runtime = document.get("runtime", {})
        if not isinstance(runtime, Mapping):
            raise EnvironmentBundleError("environment runtime must be an object")
        _require_keys(
            runtime,
            required=set(),
            optional={"inter_agent_collision_penalty_coef"},
            label="environment runtime",
        )
        coefficient = runtime.get("inter_agent_collision_penalty_coef", 0.0)
        if (
            isinstance(coefficient, bool)
            or not isinstance(coefficient, (int, float))
            or not math.isfinite(coefficient)
            or coefficient < 0
        ):
            raise EnvironmentBundleError(
                "inter_agent_collision_penalty_coef must be a finite non-negative number"
            )
        try:
            from omnipiano.multiagent.compile import compile_task

            compile_task(task["spec"])
        except (TypeError, ValueError) as exc:
            raise EnvironmentBundleError(f"invalid MARL task specification: {exc}") from exc
    else:
        _require_keys(
            task,
            required={"source", "environment_id"},
            label="environment task",
        )
        if task["source"] != "registered":
            raise EnvironmentBundleError(
                f"{track} bundles require task.source='registered'"
            )
        environment_id = task["environment_id"]
        if not isinstance(environment_id, str) or environment_id not in _registered_ids(track):
            raise EnvironmentBundleError(
                f"{environment_id!r} is not a registered {track} environment"
            )
        if "runtime" in document:
            raise EnvironmentBundleError(
                f"runtime overrides are not supported for registered {track} bundles"
            )
    return document


def fingerprint_environment_spec(value: Mapping[str, Any]) -> str:
    """Return the FNV-1a fingerprint used by the browser exporter."""

    document = validate_environment_spec(value)
    source = json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    # JavaScript's charCodeAt iterates UTF-16 code units, not Unicode codepoints.
    encoded = source.encode("utf-16-le")
    result = 0x811C9DC5
    for index in range(0, len(encoded), 2):
        result ^= encoded[index] | (encoded[index + 1] << 8)
        result = (result * 0x01000193) & 0xFFFFFFFF
    return f"fnv1a-{result:08x}"


def _validate_manifest(
    specification: Mapping[str, Any], manifest: Mapping[str, Any]
) -> None:
    _require_keys(
        manifest,
        required={
            "bundle_schema_version",
            "generator",
            "environment_name",
            "track",
            "api",
            "python_package",
            "import_statement",
            "task_fingerprint",
        },
        label="environment manifest",
    )
    expected = {
        "bundle_schema_version": ENVIRONMENT_BUNDLE_SCHEMA_VERSION,
        "environment_name": specification["name"],
        "track": specification["track"],
        "api": specification["api"],
        "task_fingerprint": fingerprint_environment_spec(specification),
    }
    mismatches = [
        name for name, value in expected.items() if manifest.get(name) != value
    ]
    if mismatches:
        raise EnvironmentBundleError(
            f"environment manifest does not match task.json: {mismatches}"
        )
    package = manifest["python_package"]
    if not isinstance(package, str) or not _PACKAGE.fullmatch(package):
        raise EnvironmentBundleError("manifest python_package is not importable")
    if manifest["import_statement"] != f"from {package} import make_env":
        raise EnvironmentBundleError("manifest import_statement is inconsistent")


def load_environment_spec(
    task_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load an exported task and optionally verify its companion manifest."""

    specification = validate_environment_spec(_read_json(task_path, label="task.json"))
    if manifest_path is not None:
        manifest = _read_json(manifest_path, label="manifest.json")
        _validate_manifest(specification, manifest)
    return specification


def make_env_from_spec(
    specification: Mapping[str, Any],
    *,
    seed: int | None = None,
    mode: str = "train",
    **kwargs: Any,
):
    """Construct the Gymnasium or PettingZoo environment described by a bundle."""

    document = validate_environment_spec(specification)
    track = document["track"]
    if track == "marl":
        if mode != "train":
            raise EnvironmentBundleError(
                "custom MARL bundles do not define a train/eval mode switch"
            )
        from omnipiano.multiagent import make_parallel_from_task
        from omnipiano.multiagent.compile import compile_task

        task = compile_task(document["task"]["spec"])
        for name, value in document.get("runtime", {}).items():
            kwargs.setdefault(name, value)
        return make_parallel_from_task(task, seed=seed, **kwargs)

    if track == "safety":
        from omnipiano.safety.suite import register_all

        register_all()
    import omnipiano

    if seed is not None:
        kwargs["seed"] = seed
    return omnipiano.make(
        document["task"]["environment_id"],
        mode=mode,
        **kwargs,
    )


__all__ = [
    "ENVIRONMENT_BUNDLE_FORMAT",
    "ENVIRONMENT_BUNDLE_SCHEMA_VERSION",
    "EnvironmentBundleError",
    "fingerprint_environment_spec",
    "load_environment_spec",
    "make_env_from_spec",
    "validate_environment_spec",
]
