# Unified experiment control plane

`omnipiano.experiments` is an additive control plane over the four existing
training backends. It gives Standard, Robust, Safe, and Multi-Agent RL one
versioned JSON contract without changing their trainers.

The pipeline is deliberately split into inspectable stages:

```text
schema-v3 JSON -> validate -> resolve seeds -> bind backend -> materialize -> launch
```

## Command line

Use any file in `examples/` as a starting point:

```bash
# Structural and capability validation.
python -m omnipiano.experiments validate \
  omnipiano/experiments/examples/marl.json

# Resolved defaults and one run per seed, still backend-neutral.
python -m omnipiano.experiments plan \
  omnipiano/experiments/examples/marl.json

# Exact existing-backend commands, without writes or processes.
python -m omnipiano.experiments bind \
  omnipiano/experiments/examples/marl.json

# Preview paths/artifacts, then prepare them.
python -m omnipiano.experiments materialize \
  omnipiano/experiments/examples/marl.json --dry-run
python -m omnipiano.experiments materialize \
  omnipiano/experiments/examples/marl.json

# Preview, then start detached training processes.
python -m omnipiano.experiments launch \
  omnipiano/experiments/examples/marl.json --dry-run
python -m omnipiano.experiments launch \
  omnipiano/experiments/examples/marl.json

python -m omnipiano.experiments status --root runs
python -m omnipiano.experiments stop \
  runs/EXPERIMENT/RUN/.omnipiano/process.json
```

`catalog` reports only algorithms the current backend can actually bind;
unfinished declarations are opt-in:

```bash
python -m omnipiano.experiments catalog
python -m omnipiano.experiments catalog --track marl --include-unavailable
```

## Local UI and API

An installed wheel contains the compiled composer. Start its read-only local
catalog API and browser UI together from any workspace:

```bash
omnipiano task-config
# Headless/remote shell: print the URL without opening a browser.
omnipiano task-config --no-browser
```

The composer binds only to `127.0.0.1`, chooses an available port by default,
and cannot materialize or launch runs. It exports environment bundles and
baseline JSON; execution stays an explicit CLI step. Repository contributors
can still run the Vite development server described in `ui/README.md`.

The separate full experiments API remains available for CLI development:

```bash
python -m omnipiano.experiments serve --allowed-root runs
```

## Use an exported environment in another project

`Export Environment` produces an algorithm-independent zip rather than a copy
of OmniPiano. Extract its `omnipiano_env_*` directory into the user's algorithm
workspace and import the generated adapter:

```python
from omnipiano_env_winter_wind_2h import make_env

env = make_env(seed=0)
```

`task.json` contains the versioned environment identity/topology and
`manifest.json` binds that task to the generated import path with a deterministic
fingerprint. `omnipiano.environment_bundle` validates both before dispatching to
the Gymnasium or PettingZoo constructor. Algorithm and training parameters are
deliberately absent from this bundle.

## Run an exported baseline

The installed top-level command validates the schema, resolves defaults, fans
out all seeds, binds the existing track adapter, writes launch manifests, and
starts each run without using a shell:

```bash
# Inspect only: no files and no processes.
omnipiano experiment.json --dry-run

# Materialize and launch detached processes.
omnipiano experiment.json
```

Use `--workspace PATH` to choose the base for relative output paths, and
`--allowed-root PATH` to impose a stricter containment boundary. Repeating a
launch never overwrites existing artifacts or process state. Standard baseline
entrypoints are installed with the base package; Robust and MARL need
`omnipiano[torchrl]` and `omnipiano[marl]` respectively. Follow the pinned
Safety quick start for that backend's intentionally isolated dependency stack.

## Safety properties

- all backend commands come from repository-owned adapters;
- subprocesses receive an argument vector with `shell=False`;
- generated files and runs are confined to the configured allowed root;
- materialization never overwrites content it did not create;
- every run records its command, environment, PID, and logs under
  `.omnipiano/`;
- duplicate launch attempts fail closed;
- stopping checks PID identity before sending `SIGTERM`;
- the HTTP service binds only to loopback and rejects non-loopback origins.

The canonical request schema is
`contract/experiment-v3.schema.json`. Backend-specific representability is
checked by `adapters/`, while `catalog.py` is the shared capability source of
truth. Existing backend entrypoints remain directly usable and unchanged.
