# Quick Start

This guide installs OmniPiano, prepares the Piano Fingering Dataset, and shows
two ways to use the benchmark: export a configured environment from the Task
Composer, or open an existing registered task directly.

## Create environment

OmniPiano targets Linux with Python 3.10 or newer. Windows users can follow the
same commands inside WSL2. Install the required native packages first:

```bash
sudo apt-get update
sudo apt-get install -y build-essential fluidsynth libfluidsynth-dev portaudio19-dev ffmpeg libegl1 libgl1
```

Create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Conda or Miniforge can be used instead.

## Install OmniPiano

### Route A: install from PyPI

This is the recommended route for benchmark users:

```bash
pip install omnipiano
```

### Route B: install from source

Use an editable source installation when developing OmniPiano itself:

```bash
git clone https://github.com/SAIL-Research-Lab/omnipiano.git
cd omnipiano
python -m pip install -e .
```

Both routes provide the same `omnipiano` and `robopianist` commands and the
same Python imports. Optional trainer dependencies can be installed from PyPI
with `omnipiano[standard]`, `omnipiano[torchrl]`, or `omnipiano[marl]`; append
the same extra name to `pip install -e '.[...]'` for a source installation.

OmniPiano bundles the Shadow Hand model files and the default
`TimGM6mb.sf2` soundfont. You do not need to initialize a Git submodule or run
the original RoboPianist `install_deps.sh` script.

## Prepare the PIG dataset

Benchmark tasks use pieces from the
[Piano Fingering Dataset (PIG)](https://beam.kisarazu.ac.jp/~saito/research/PianoFingeringDataset/).
Download `PianoFingeringDataset_v1.2.zip` from the dataset website, extract it,
and preprocess the fingering files:

```bash
robopianist preprocess --dataset-dir /PATH/TO/PianoFingeringDataset_v1.2
robopianist --check-pig-exists
```

## Verify the installation

The built-in debug piece provides a quick smoke test without the PIG dataset:

```bash
python -c "from omnipiano.envs.robopianist import suite; env = suite.load('RoboPianist-debug-TwinkleTwinkleLittleStar-v0'); print('OK')"
```

After preprocessing PIG, verify a benchmark task:

```bash
python -c "from omnipiano import make; env = make('OmniPiano-ClairDeLune-CollisionSafe-v0'); print('OK')"
```

## Route 1: configure and export an environment

Start the installed Task Composer from the user's algorithm workspace:

```bash
omnipiano task-config
```

Configure the task in the browser and click **Export Environment**. Multi-Agent
RL supports a custom hand/agent/range topology for a selected piece; Standard,
Robust and Safe RL currently guide the user through their registered task
catalogs.

Extract the downloaded directory into the algorithm workspace:

```bash
unzip omnipiano_env_<environment-name>.zip -d /path/to/your/algorithm
cd /path/to/your/algorithm
```

Import the generated adapter exactly as stated in its README:

```python
from omnipiano_env_winter_wind_2h import make_env

env = make_env(seed=0)
observation, info = env.reset(seed=0)
```

The exported directory contains the task specification, integrity manifest and
a thin adapter. Simulation code remains in the installed `omnipiano` package,
and PIG pieces still require the locally preprocessed PIG dataset.

## Route 2: use an existing registered environment

OmniPiano single-agent tasks follow the standard Gymnasium API:

```python
from omnipiano import make

env = make("OmniPiano-ClairDeLune-CollisionSafe-v0")
observation, info = env.reset(seed=42)

terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    # Safety cost remains separate from the musical reward.
    step_cost = info["step_safety/cost_total"]

print("musical F1:", info["episode_task/f1"])
print("episode safety cost:", info["episode_safety/cost_total"])
env.close()
```

The random policy above is only an interface demonstration. Meaningful musical
performance requires training a policy with an RL algorithm. Registered
Multi-Agent tasks use the PettingZoo `ParallelEnv` interface; see the main
README for the corresponding example and task catalog.
