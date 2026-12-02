# Releasing OmniPiano

OmniPiano publishes source and wheel distributions through PyPI Trusted
Publishing. Long-lived PyPI API tokens must not be stored in this repository.

## One-time setup

Create separate pending Trusted Publishers on TestPyPI and PyPI with these
values:

| Field | Value |
| --- | --- |
| PyPI project name | `omnipiano` |
| GitHub owner | `SAIL-Research-Lab` |
| GitHub repository | `omnipiano` |
| Workflow filename | `publish.yml` |
| TestPyPI environment | `testpypi` |
| PyPI environment | `pypi` |

The TestPyPI and PyPI accounts are separate, so this setup must be completed on
both sites. A pending publisher does not reserve the project name before its
first successful upload.

After the first release, add at least one additional trusted project owner in
PyPI's project settings. Each owner should use an individual account with 2FA.

## Validate a release candidate

From a clean checkout:

```bash
python -m pip install -e ".[test,build]"
cd ui && npm ci && npm test && npm run build && cd ..
git diff --exit-code -- omnipiano/task_config/static
python -m pytest -q -rs \
  omnipiano/tests/test_environment_bundle.py \
  omnipiano/tests/test_task_config.py \
  omnipiano/tests/test_packaging.py \
  omnipiano/tests/test_experiments_adapters.py \
  omnipiano/tests/test_experiments_catalog.py \
  omnipiano/tests/test_experiments_core.py \
  omnipiano/tests/test_experiments_execution.py
python -m build
python -m twine check dist/*
# The wheel intentionally exports both omnipiano and the robopianist
# compatibility namespace.
python -m check_wheel_contents --ignore W009 dist/*.whl
```

Run the `Publish Python package` workflow manually to upload the current commit
to TestPyPI. Test the exact artifact in a fresh virtual environment:

```bash
python -m venv /tmp/omnipiano-testpypi
source /tmp/omnipiano-testpypi/bin/activate
python -m pip install \
  --index-url https://test.pypi.org/simple/ \
  --no-deps omnipiano==0.1.1
omnipiano --version
```

TestPyPI does not mirror every dependency from PyPI, so dependency resolution
must be tested separately against the locally built wheel or the final PyPI
release.

The base install contains the benchmark environments and task composer. The
integrated Standard-RL trainers are deliberately isolated in
`omnipiano[standard]` so installing an environment package does not download a
multi-gigabyte PyTorch stack. Other trainer families use their corresponding
extras or isolated environments documented in the main README.

## Publish a final release

1. Update `omnipiano/_version.py` to a version that has never been uploaded.
2. Merge the tested release commit into `main`.
3. Create a GitHub release whose tag matches that version, for example
   `v0.1.1`.
4. Publishing the GitHub release triggers `.github/workflows/publish.yml` and
   uploads the artifacts to PyPI.
5. Install `omnipiano==<version>` in a fresh environment and run the CLI and
   exported-environment smoke tests.

PyPI files and version numbers are immutable. Never attempt to replace an
existing release; increment the version and publish a new release instead.

## Anonymous-review boundary

The reviewer-facing anonymous site and its `re` branch are a separate frozen
artifact. Do not merge, cherry-pick, or publish release changes to that branch,
and do not link the public PyPI, GitHub, documentation, or project sites from
the anonymous artifact while double-blind review is active.
