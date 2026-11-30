"""Setuptools package discovery for the PEP 517/621 build configuration."""

import os

from setuptools import find_namespace_packages, setup

omni_pkgs = find_namespace_packages(
    include=["omnipiano", "omnipiano.*"],
    exclude=["omnipiano.envs.robopianist", "omnipiano.envs.robopianist.*"],
)

rp_pkgs = find_namespace_packages(
    where="omnipiano/envs",
    include=["robopianist", "robopianist.*"],
)

# Keep the established reference trainers in ``examples/`` for repository
# users while installing them under the collision-free OmniPiano namespace.
baseline_pkgs = ["omnipiano.baselines"]

pkg_dir = {}
for pkg in rp_pkgs:
    pkg_dir[pkg] = os.path.join("omnipiano", "envs", *pkg.split("."))
pkg_dir["omnipiano.baselines"] = "examples"

setup(
    packages=omni_pkgs + rp_pkgs + baseline_pkgs,
    package_dir=pkg_dir,
    package_data={
        "robopianist": [
            "py.typed",
            "models/hands/third_party/shadow_hand/LICENSE",
            "models/hands/third_party/shadow_hand/*.xml",
            "models/hands/third_party/shadow_hand/*.png",
            "models/hands/third_party/shadow_hand/assets/*.obj",
            "music/data/rousseau/*.mid",
            "music/data/rousseau/*.midi",
            "soundfonts/*.sf2",
            "suite/*.png",
        ],
        "omnipiano.multiagent": [
            "configs/*.json",
            "configs/*.md",
            "configs/examples/*.json",
            "configs/examples/*.md",
            "configs/scho_winterwind_5x5x3/*.json",
            "configs/scho_winterwind_5x5x3/*.md",
            "configs/scho_winterwind_5x5x3/*.txt",
            "configs/scho_winterwind_5x5x3/*.sh",
            "configs/scho_winterwind_5x5x3/*.sha256",
            "configs/scho_winterwind_5x5x3/tasks/*.json",
            "configs/scho_winterwind_5x5x3/runs/*.json",
            "reproduction/*.md",
            "external/*.md",
            "external/*.sh",
            "external/vendor_manifest/*.txt",
        ],
        "omnipiano.experiments": [
            "contract/*.json",
            "examples/*.json",
        ],
        "omnipiano.task_config": [
            "static/index.html",
            "static/assets/*",
        ],
    },
    # Runtime resources are declared explicitly above.  Keeping manifest-based
    # package data disabled prevents the source-layout robopianist tree from
    # being copied a second time under ``omnipiano.envs`` in wheels.
    include_package_data=False,
)
