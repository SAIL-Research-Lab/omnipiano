"""Distribution-level invariants for the installable OmniPiano package."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import omnipiano


def _package_root(package: str) -> Path:
    spec = find_spec(package)
    assert spec is not None, f"package {package!r} is not importable"
    assert spec.submodule_search_locations, f"package {package!r} has no package root"
    return Path(next(iter(spec.submodule_search_locations)))


def test_distribution_has_one_public_version() -> None:
    assert omnipiano.__version__ == "0.1.0"


def test_robopianist_runtime_resources_are_packaged() -> None:
    root = _package_root("robopianist")
    required = (
        "py.typed",
        "models/hands/third_party/shadow_hand/LICENSE",
        "models/hands/third_party/shadow_hand/left_hand.xml",
        "models/hands/third_party/shadow_hand/assets/palm.obj",
        "music/data/rousseau/nocturne-trimmed.mid",
        "soundfonts/TimGM6mb.sf2",
        "suite/robopianist.png",
    )

    missing = [relative for relative in required if not (root / relative).is_file()]
    assert not missing, f"missing RoboPianist package resources: {missing}"


def test_experiment_contract_and_reproduction_configs_are_packaged() -> None:
    root = _package_root("omnipiano")
    required = (
        "experiments/contract/experiment-v3.schema.json",
        "experiments/examples/standard.json",
        "experiments/examples/robust.json",
        "experiments/examples/safety.json",
        "experiments/examples/marl.json",
        "environment_bundle.py",
        "task_config/static/index.html",
        "multiagent/configs/scho_winterwind_5x5x3/manifest.json",
        "multiagent/configs/scho_winterwind_5x5x3/tasks/base.json",
        "multiagent/configs/scho_winterwind_5x5x3/runs/00_scho_v2_winterwind_5x5x3_f33ec7c_base_ippo_s0_c01_10M.json",
    )

    missing = [relative for relative in required if not (root / relative).is_file()]
    assert not missing, f"missing OmniPiano package resources: {missing}"

    assets = tuple((root / "task_config/static/assets").glob("*"))
    assert assets, "packaged task composer has no compiled assets"
