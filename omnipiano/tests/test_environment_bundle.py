"""Portable environment-bundle validation and construction tests."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from omnipiano.environment_bundle import (
    EnvironmentBundleError,
    fingerprint_environment_spec,
    load_environment_spec,
    make_env_from_spec,
    validate_environment_spec,
)


STANDARD_SPEC = {
    "schema_version": 1,
    "format": "omnipiano.environment",
    "name": "winter_wind_2h",
    "track": "standard",
    "api": "gymnasium",
    "task": {
        "source": "registered",
        "environment_id": "OmniPiano-WinterWind-TwoHand-GeneralRL-v0",
    },
}

MARL_SPEC = {
    "schema_version": 1,
    "format": "omnipiano.environment",
    "name": "winter_wind_4h_2a",
    "track": "marl",
    "api": "pettingzoo_parallel",
    "task": {
        "source": "custom",
        "spec": {
            "name": "winter-wind-4h-2a",
            "song": "WinterWind",
            "num_hands": 4,
            "num_agents": 2,
            "assignment": "explicit",
            "sustain_owner": "agent_1",
            "agents": [
                {
                    "name": "agent_1",
                    "hand_ids": [0, 1],
                    "action_key_range": [1, 44],
                    "observation_key_range": [1, 44],
                    "visible_teammate_hands": [],
                },
                {
                    "name": "agent_2",
                    "hand_ids": [2, 3],
                    "action_key_range": [45, 88],
                    "observation_key_range": [45, 88],
                    "visible_teammate_hands": [],
                },
            ],
        },
    },
    "runtime": {"inter_agent_collision_penalty_coef": 0.1},
}


def _manifest(specification: dict, package: str = "omnipiano_env_winter_wind") -> dict:
    return {
        "bundle_schema_version": 1,
        "generator": "OmniPiano Experiment Composer",
        "environment_name": specification["name"],
        "track": specification["track"],
        "api": specification["api"],
        "python_package": package,
        "import_statement": f"from {package} import make_env",
        "task_fingerprint": fingerprint_environment_spec(specification),
    }


def test_registered_spec_is_validated_and_detached() -> None:
    source = deepcopy(STANDARD_SPEC)
    validated = validate_environment_spec(source)
    validated["task"]["environment_id"] = "changed"

    assert source == STANDARD_SPEC
    assert fingerprint_environment_spec(source) == "fnv1a-65401655"


def test_marl_spec_matches_the_existing_pure_compiler() -> None:
    validated = validate_environment_spec(MARL_SPEC)
    assert validated["task"]["spec"]["num_agents"] == 2


def test_loader_verifies_manifest_and_detects_task_tampering(tmp_path: Path) -> None:
    task_path = tmp_path / "task.json"
    manifest_path = tmp_path / "manifest.json"
    task_path.write_text(json.dumps(STANDARD_SPEC), encoding="utf-8")
    manifest_path.write_text(json.dumps(_manifest(STANDARD_SPEC)), encoding="utf-8")

    assert load_environment_spec(
        task_path, manifest_path=manifest_path
    ) == STANDARD_SPEC

    changed = deepcopy(STANDARD_SPEC)
    changed["name"] = "changed"
    task_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(EnvironmentBundleError, match="does not match task.json"):
        load_environment_spec(task_path, manifest_path=manifest_path)


def test_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    task_path = tmp_path / "task.json"
    task_path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")

    with pytest.raises(EnvironmentBundleError, match="duplicate JSON key"):
        load_environment_spec(task_path)


def test_registered_constructor_forwards_only_runtime_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import omnipiano

    observed = {}

    def fake_make(environment_id, **kwargs):  # noqa: ANN001
        observed["environment_id"] = environment_id
        observed["kwargs"] = kwargs
        return "gym-env"

    # Write the lazy public attribute directly so the test does not initialize
    # MuJoCo merely to replace the constructor.
    monkeypatch.setitem(omnipiano.__dict__, "make", fake_make)
    result = make_env_from_spec(
        STANDARD_SPEC,
        seed=7,
        mode="eval",
        eval_noise_scale=0.5,
    )

    assert result == "gym-env"
    assert observed == {
        "environment_id": "OmniPiano-WinterWind-TwoHand-GeneralRL-v0",
        "kwargs": {"mode": "eval", "seed": 7, "eval_noise_scale": 0.5},
    }


def test_marl_constructor_uses_compiler_and_runtime_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = {}

    def fake_compile(spec):  # noqa: ANN001
        observed["spec"] = spec
        return "resolved-task"

    def fake_make(task, **kwargs):  # noqa: ANN001
        observed["task"] = task
        observed["kwargs"] = kwargs
        return "parallel-env"

    monkeypatch.setattr("omnipiano.multiagent.compile.compile_task", fake_compile)
    monkeypatch.setattr("omnipiano.multiagent.make_parallel_from_task", fake_make)

    result = make_env_from_spec(MARL_SPEC, seed=3)

    assert result == "parallel-env"
    assert observed["task"] == "resolved-task"
    assert observed["kwargs"] == {
        "seed": 3,
        "inter_agent_collision_penalty_coef": 0.1,
    }


@pytest.mark.parametrize(
    "mutation",
    (
        lambda value: value.update({"algorithm": {"name": "ppo"}}),
        lambda value: value.update({"api": "pettingzoo_parallel"}),
        lambda value: value["task"].update({"environment_id": "unknown"}),
    ),
)
def test_spec_fails_closed_on_non_environment_content(mutation) -> None:  # noqa: ANN001
    value = deepcopy(STANDARD_SPEC)
    mutation(value)
    with pytest.raises(EnvironmentBundleError):
        validate_environment_spec(value)
