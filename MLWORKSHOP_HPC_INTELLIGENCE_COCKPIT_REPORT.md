# ML Workshop HPC Intelligence Cockpit Report

## What Was Implemented

- Added a read-only parser package, `mlworkshop_intel`, for manually synced Slurm logs and transformer metrics.
- Added `scripts/summarize_hpc_sync.py` for local JSON summaries.
- Added `scripts/summarize_research_streams.py` for metadata-only notebook and stream summaries.
- Added `hpc_sync/` as the manual artifact landing zone with safety documentation.
- Added a new Next.js frontend under `frontend/`.
- Added parser tests for partial imports, malformed JSONL rows, stale snapshots, and completed logs.
- Added research-stream tests for notebook metadata import, missing notebooks, config detection, and the four-stream registry.

## Manual HPC Sync Model

The cockpit assumes the active training run lives on remote Slurm infrastructure.

Milestone 1 reads only local copies of:

- `arcticpenguin-<jobid>.out`
- `metrics.jsonl`

It does not implement:

- SSH
- Slurm job control
- remote filesystem reads
- checkpoint downloads
- training restarts
- remote mutation

## Physics-AI / PINNs Intelligence Surface

The cockpit now treats ML Workshop as a four-stream research platform:

- `transformer_systems`
- `turbulence_forecasting`
- `mhd_hybrid_pinn`
- `scientific_modeling_agent`

The notebook importer reads only safe metadata:

- headings
- markdown cell count
- code cell count
- outputs-present flag
- referenced configs

It does not ingest notebook outputs, checkpoint contents, large generated artifacts, or remote HPC state.

## Cockpit Surfaces

- Run Import Ledger
- Training Observatory
- Slurm Log Reader
- Post-Run Readiness
- Research Stream Map
- Physics-AI Observatory
- PINN / Hybrid Model Panel
- Scientific Agent Panel

## Data Model

Implemented first-pass equivalents for:

- `RunImport`
- `SlurmLogSummary`
- `TrainingMetricSeries`
- `RunHealth`
- `ResearchStream`
- `NotebookSummary`
- research notes placeholder

## Ayuba Integration Path

Ayuba should treat `scripts/summarize_hpc_sync.py` output as the canonical project-context artifact for the current transformer run.
Ayuba should treat `scripts/summarize_research_streams.py` output as the canonical project-context artifact for ML Workshop research streams.

Recommended future artifact path:

```bash
python scripts/summarize_hpc_sync.py \
  --sync-root hpc_sync \
  --write artifacts_transformer/imports/latest_summary.json

python scripts/summarize_research_streams.py \
  --write artifacts_transformer/imports/research_streams_summary.json
```

Ayuba can then ingest the summary as read-only project evidence for questions such as:

- What is the latest known transformer run state?
- What changed between synced imports?
- What should be tested when training finishes?
- What scientific ML streams exist in ML Workshop?
- What is the current MHD/PINN state?
- Which stream needs the next code push?

## Verification

Commands run:

```bash
pytest -q tests/test_hpc_sync.py
pytest -q
python scripts/summarize_hpc_sync.py --sync-root hpc_sync
python scripts/summarize_research_streams.py --write artifacts_transformer/imports/research_streams_summary.json
cd frontend && npm install
cd frontend && npm run lint
cd frontend && npm run build
```

Results:

- Parser tests: `8 passed`
- Summary CLI: passed with empty-sync warning
- Research stream CLI: passed and generated `artifacts_transformer/imports/research_streams_summary.json`
- Frontend install: passed with an npm engine warning
- Frontend lint: passed
- Frontend build: passed
- Ayuba Lab Intelligence tests: `9 passed`

## Known Limitations

- The cockpit currently shows local snapshot state only.
- There is no live remote job status.
- There is no checkpoint manifest ingestion yet.
- There is no completed-run evaluation runner yet.
- Ayuba integration is via local summary artifacts, not a live backend bridge.
- Physics-AI notebooks remain notebook-first; importable scientific modules are still a future refactor.
