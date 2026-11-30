# OmniPiano Experiment Composer

This local web UI edits the same schema-v3 experiment document consumed by
`omnipiano.experiments`. It does not contain a second contract or reimplement
the four trainers.

## Run locally

Installed users do not need Node.js:

```bash
omnipiano task-config
```

The baseline JSON downloaded from the expanded workflow can then be previewed
or launched from the user's own workspace:

```bash
omnipiano experiment.json --dry-run
omnipiano experiment.json
```

The default **Export Environment** action instead downloads an
algorithm-independent zip. Extract its single `omnipiano_env_*` directory into
an algorithm workspace and import `make_env` from that directory. Its task and
manifest are checked by the installed `omnipiano.environment_bundle` boundary
before any simulator is constructed.

For frontend development, run from the repository root:

```bash
cd ui
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. The development command starts both the
loopback experiment API and Vite. If the API is already running, it is reused.
Use `npm run dev:ui` only when managing the API separately.

The single scrollable page lets a user:

- select Standard, Robust, Safe, or Multi-Agent RL;
- select a registered task (or define an exact custom MARL topology);
- export the configured environment as a portable ZIP containing `task.json`,
  an importable Python adapter, a manifest, and a runnable smoke test;
- optionally reveal the reference-baseline workflow and full experiment JSON;
- choose only algorithms and parameters accepted by that track;
- configure seeds, budget, evaluation, video, compute, tracking, and output;
- inspect, import, copy, or download the canonical JSON.

Advanced controls live on the panel they affect. The UI fetches algorithms
and environment choices from the local API, imports the canonical JSON schema
and examples from `omnipiano/experiments/`, and keeps no duplicate catalog.

## Verification

```bash
cd ui
npm test
npm run build
```

The installed `task-config` API is loopback-only and read-only: it serves the
compiled UI plus environment/catalog queries and cannot launch training. The
development command continues to use the fuller experiments API so backend
developers can exercise it independently.
