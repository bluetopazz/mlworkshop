# ML Workshop HPC Reconciliation Report

Date: 2026-06-03

## Environment Activation Used

```bash
export MAMBA_ROOT_PREFIX="$HOME/mamba"
eval "$($HOME/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate torch-gpu
```

- Active python: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- Python version: `3.11.13`

## Branches

- Reconciliation branch: `reconcile/model-eval-with-hpc`
- Started from HPC branch: `fix/hf-token-git-hygiene` at `f5bb146`
- Frontend/eval branch reconciled: `origin/feature/model-eval-worksuite-local`
- Imported worksuite commits:
  - `0dd118f` (`5ae4dfb` cherry-picked): cockpit/frontend scaffold required by the eval worksuite
  - `6afacb0` (`ab0d2a8` cherry-picked): model eval worksuite frontend and API

## Legacy Artifacts Used

- Base checkpoint: `artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`
- Tokenizer model: `artifacts_transformer/tokenizer/spm_32000.model`
- Tokenizer vocab: `artifacts_transformer/tokenizer/spm_32000.vocab`
- Tokenizer metadata: `artifacts_transformer/manifests/token_manifest.json`
- Training/model bundle: `artifacts_transformer/launch/dense_base_bundle.json`
- Corpus/tokenizer recipe: `artifacts_transformer/corpus_recipe.json`

## Model And Tokenizer Metadata

- Checkpoint file exists and is not an LFS pointer.
- Checkpoint size: `1456210794` bytes
- Tokenizer vocab file line count: `32000`
- Special tokens from manifest/vocab:
  - `pad_id=0`
  - `bos_id=1`
  - `eos_id=2`
  - `unk_id=3`
- Model architecture from `dense_base_bundle.json`:
  - `vocab_size=32000`
  - `max_seq_len=2048`
  - `d_model=768`
  - `n_layers=18`
  - `n_heads=12`
  - `n_kv_heads=4`
  - `mlp_ratio=3.5`
  - `qk_norm=true`
  - `tie_embeddings=true`
- Base training config from `dense_base_bundle.json`:
  - `run_name=small_frontier_dense`
  - `stage_name=base_pretrain`
  - `learning_rate=3e-4`
  - `grad_accum_steps=8`
  - `micro_batch_size=2`
  - `max_steps=500000`

## Reconciliation Changes Applied

- Kept the imported frontend/workbench intact and reconciled it on top of the current HPC branch instead of rebasing onto the local frontend branch.
- Added exact legacy artifact resolution in Python using env-overridable paths instead of "first tokenizer found" discovery.
- Added support for these env overrides:
  - `MODEL_CHECKPOINT_PATH`
  - `TOKENIZER_MODEL_PATH`
  - `TOKENIZER_VOCAB_PATH`
  - `TOKENIZER_METADATA_PATH`
  - `MODEL_BUNDLE_PATH`
  - `MODEL_EVAL_RESULTS_PATH`
- Updated backend runtime status to expose:
  - exact checkpoint path
  - tokenizer model/vocab/metadata paths
  - tokenizer vocab size
  - tokenizer special token ids
  - config bundle path
- Tightened tokenizer compatibility checks so runtime loading now rejects:
  - tokenizer vocab size mismatches against model embeddings
  - manifest/model special token mismatches
- Updated the smoke-test script to use resolved artifact paths and include tokenizer encode/decode compatibility checks when dependencies are available.
- Updated frontend Node-side execution defaults to use `python3` instead of a hardcoded macOS Anaconda path.
- Generated frontend-readable artifact summary at `artifacts_transformer/imports/model_artifacts_summary.json`.

## Discrepancies Found

- `origin/feature/model-eval-worksuite-local` depends on an earlier cockpit/frontend commit (`5ae4dfb`); cherry-picking only the top eval commit is incomplete.
- The imported eval runtime originally hardcoded the base checkpoint path and chose the first `.model` file it found, which is unsafe here because this repo also contains `artifacts_500m_kb/tokenizer/spm_unigram.model`.
- The earlier exit `137` diagnosis came from running torch-backed work from the wrong node (`segfault`), not from a broken checkpoint or missing tokenizer.
- `segfault` is a non-GPU Slurm node with effectively no usable memory for this workload.
- The earlier npm/DNS failures were caused by the sandboxed execution context used by this agent, not by an HPC-wide network block.
- Persistent npm config writes are still constrained here because `~/.npmrc` is on a read-only filesystem (`EROFS`), so retries must use one-shot env/CLI settings.
- There are pre-existing local notebook changes unrelated to this work:
  - modified `MHD_64.ipynb`
  - untracked `dense_eval.ipynb`
  - untracked `posttrain_eval.ipynb`

## Verification Run

- `git status --short --branch`
- `git branch --all --verbose --no-abbrev`
- `git log --oneline --decorate -5`
- `git fetch origin`
- `git diff --stat HEAD..origin/feature/model-eval-worksuite-local`
- `python3 -m py_compile mlworkshop_intel/model_artifacts.py mlworkshop_intel/model_eval.py scripts/test_base_model_checkpoint.py scripts/model_eval_cli.py scripts/summarize_model_artifacts.py`
- `python3 scripts/summarize_model_artifacts.py --repo-root . --write artifacts_transformer/imports/model_artifacts_summary.json --no-tensor-inspect --no-sha`
- `python3 scripts/model_eval_cli.py --repo-root . --action status`
- `wc -l artifacts_transformer/tokenizer/spm_32000.vocab`
- `sed -n '1,8p' artifacts_transformer/tokenizer/spm_32000.vocab`
- `micromamba activate torch-gpu`
- `python -V`
- `python -c` metadata lookup for `torch` and `sentencepiece`
- SentencePiece live encode/decode against `artifacts_transformer/tokenizer/spm_32000.model`
- `python scripts/test_base_model_checkpoint.py --repo-root . --seq-len 8 --batch-size 1`
- `python scripts/model_eval_cli.py --repo-root . --action status`
- `python scripts/model_eval_cli.py --repo-root . --action next-token --input /tmp/mlw-next-token.json`
- `python scripts/model_eval_cli.py --repo-root . --action generate --input /tmp/mlw-generate.json`
- `pytest -q tests/test_model_artifacts.py tests/test_model_eval.py`
- `hostname`
- `free -h`
- `/usr/bin/time -v python - <<'PY' ... import torch ...`
- `sinfo -o '%P %a %D %G %m %l %N'`
- `scontrol show node segfault`
- `scontrol show node corruption`
- `sbatch scripts/mlworkshop_eval_smoke.slurm`
- `sacct -j 32748 --format=JobID,JobName,Partition,State,ExitCode,Elapsed,NodeList`
- `npm ci` in `frontend/` with `/tmp` npm cache
- `npm run build` in `frontend/`
- `npm config get registry`
- `getent hosts registry.npmjs.org`
- Python DNS lookup for `registry.npmjs.org` and `www.npmjs.com`
- `curl -I https://registry.npmjs.org/next`
- `npm ping --registry=https://registry.npmjs.org/`
- `ls -l frontend/node_modules/.bin/next`
- `npm ci --registry=https://registry.npmjs.org/ --prefer-online --no-audit --no-fund --fetch-retries=5 --fetch-retry-mintimeout=20000 --fetch-retry-maxtimeout=120000`
- `npm run build`
- `sbatch /tmp/mlworkshop_netdiag.slurm`
- `sacct -j 32749 --format=JobID,JobName,Partition,State,ExitCode,Elapsed,NodeList`

## Node Diagnosis

- Current shell node: `segfault`
- `segfault` Slurm details:
  - `CPUTot=1`
  - `Gres=(null)`
  - `RealMemory=1`
  - `Partitions=ocf-hpc`
- Current shell context:
  - `free -h` showed about `7.8 GiB` RAM visible
  - `nvidia-smi` is not available
  - `/proc/self/cgroup` showed a user session scope
- Practical conclusion:
  - `segfault` is not the correct place to run full model evaluation

- Compute node used for real verification: `corruption`
- `corruption` Slurm details:
  - `Gres=gpu:nv6000:3`
  - `CPUTot=128`
  - `RealMemory=515456M`

## Runtime Verification Results

### On `segfault`

- `sentencepiece` import: success
  - version: `0.2.1`
- lightweight torch probe: success
  - version: `2.5.1`
  - `cuda False`
  - peak RSS from `/usr/bin/time -v`: `386848 kB`
- conclusion:
  - torch import itself is fine
  - this node is just unsuitable for real model runtime

### On Slurm GPU job `32748` running on `corruption`

- Slurm state: `COMPLETED`
- Slurm exit code: `0:0`
- Elapsed time: `00:00:28`
- Python: `/home/b/bl/bluetopazzz/mamba/envs/torch-gpu/bin/python`
- Python version: `3.11.13`
- torch: `2.5.1`
- sentencepiece: `0.2.1`
- CUDA availability: `True`
- CUDA device count: `1`
- `nvidia-smi` note:
  - `Failed to initialize NVML: Driver/library version mismatch`
  - this did not block torch runtime success in the job

### Tokenizer encode/decode result

- tokenizer model load: success
- vocab size: `32000`
- special tokens:
  - `bos_id=1`
  - `eos_id=2`
  - `pad_id=0`
  - `unk_id=3`
- prompt tested: `The scientist opened the notebook and`
- encoded token count: `6`
- decoded text matched the input prompt

### Model/tokenizer compatibility check

- manifest vocab size matches tokenizer model size: yes (`32000`)
- tokenizer special tokens match manifest: yes
- model bundle vocab size matches tokenizer vocab size: yes (`32000`)

### Checkpoint load result

- `scripts/test_base_model_checkpoint.py`: `passed`
- checkpoint path: `artifacts_transformer/small_frontier_dense/base_pretrain/checkpoint_latest.pt`
- checkpoint step: `499999`
- strict state-dict load:
  - missing keys: none
  - unexpected keys: none
- random-token forward pass:
  - logits shape: `[1, 8, 32000]`
  - loss: `10.472420692443848`

### Status path result

- `scripts/model_eval_cli.py --action status`: `ready`
- context length: `2048`
- tokenizer status: `present`
- sentencepiece available: `true`

### Next-token result

- prompt: `Paris is the capital of`
- status: `ok`
- top decoded token: `the`
- expected token `France` appeared at rank `2`
- this confirms the next-token path returns real decoded token strings

### Generation result

- prompt: `The scientist opened the notebook and`
- status: `ok`
- generated text:
  - `found that it contained the words "Microscope" and "Schwarzberg." The word "Schwarzberg" was on the`

### Backend tests

- `pytest -q tests/test_model_artifacts.py tests/test_model_eval.py`
- result: `8 passed`

### Frontend dependency/build result

- `npm` exists in `torch-gpu`
  - npm version: `11.6.2`
  - node version: `v24.13.0`
- npm registry config:
  - `https://registry.npmjs.org/`
- DNS/registry status in the real shell context on `segfault`:
  - `getent hosts google.com`: success
  - `getent hosts registry.npmjs.org`: success
  - `nslookup registry.npmjs.org`: success
  - `dig registry.npmjs.org`: success
  - `curl -I https://google.com`: success
  - `curl -I https://registry.npmjs.org/next`: success
  - `npm ping --registry=https://registry.npmjs.org/`: `PONG 215ms`
- DNS/registry status on compute node `corruption` via Slurm job `32749`:
  - `getent hosts google.com`: success
  - `getent hosts registry.npmjs.org`: success
  - `nslookup registry.npmjs.org`: success
  - `dig registry.npmjs.org`: success
  - `curl -I https://google.com`: success
  - `curl -I https://registry.npmjs.org/next`: success
- install result in the real shell context:
  - `npm ci` succeeded
  - `added 350 packages in 17s`
- build result in the real shell context:
  - `npm run build` succeeded
  - Next.js `16.2.6` production build completed successfully
- interpretation:
  - the earlier `EAI_AGAIN` and `next: not found` failures were specific to sandboxed/session-constrained execution, not to the HPC network or the frontend project itself

## Current Result

- Frontend/workbench code is reconciled onto the HPC branch.
- Exact legacy checkpoint/tokenizer/config paths are wired into the backend runtime.
- The frontend can now read a real artifact summary generated from the HPC artifact layout.
- The correct `torch-gpu` environment is valid.
- Real model runtime is verified successfully inside a proper Slurm GPU allocation on `corruption`.
- The earlier exit `137` issue was a node-placement problem, not a broken backend integration.
- Frontend dependencies are installed and the production build is verified successfully in the real shell context.

## Remaining Risks

- `segfault` should still be treated as an unsuitable node for torch-backed evals; use a real Slurm GPU allocation.
- NVML on `corruption` reports a driver/library mismatch even though torch CUDA runtime worked. That should be cleaned up for operational stability.
- npm config persistence via `npm config set` is still awkward here because `~/.npmrc` is read-only; use CLI/env settings instead of writing global config from this environment.

## Honest Status

The reconciliation work is structurally complete. The real legacy model runtime is verified end to end on a proper GPU compute node, and the frontend dependency install plus production build are verified in the real shell context. The remaining operational caution is only node selection for torch workloads and the read-only `~/.npmrc` behavior, not backend/frontend correctness.
