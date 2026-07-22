# Research Streams

## Stream matrix

| Stream | Core question | Primary notebooks | Reusable implementation | Principal outputs |
| --- | --- | --- | --- | --- |
| Turbulence Physics-AI | Do structured/physics-aware 3D forecasters improve scientific fidelity? | `turbulence.ipynb` | `physics_ai`, `mlworkshop_intel.physics_runtime` | `artifacts/physics_ai/turbulence/` |
| MHD Physics-AI | Can hybrid models preserve magnetic/transport structure? | `MHD_64.ipynb` | `physics_ai`, MHD losses/models | `artifacts/physics_ai/mhd/` |
| Scientific agent/planning | Can an agent select and critique PDE/ODE model families? | `scienceagentv1.ipynb` | state-space planning/registry pieces | planning eval and ledger artifacts |
| Transformer lab | What is learned by building and training a decoder model end to end? | `transformer.ipynb`, `ArcPengDensev0.ipynb`, `dense_eval.ipynb`, `posttrain_eval.ipynb` | `transformer_lab`, model eval runtime | `artifacts_transformer/`, `artifacts/eval_runs/` |
| State-space SLM | How do attention, resident SSM, graph memory, and fused kernels combine? | `SSLMv0.ipynb`, `SSLM.ipynb` | `state_space_slm_lab` | `artifacts_state_space_slm_300m/` |
| SSPM runtime | When can state-transition workloads beat conventional tabular/tensor execution? | `SSPM*.ipynb` | artifact/report driven | `sspm_*_artifacts/`, runtime reports |
| System/accelerator simulation | How might relational OS/state units or optical/state processors behave? | `SPOS.ipynb`, `SPUR.ipynb`, `SSOPU.ipynb`, `E2A.ipynb` | primarily notebook research | notebook-contained results and images |

## Turbulence forecasting

Dataset configuration is `turbulence_gravity_cooling.yaml`, describing a 64³ The Well volume with density, pressure, temperature, and three velocity components. Derived velocity magnitude is used for interpretation. The classical path is a residual 3D convolutional forecaster. The hybrid path separates flow/thermodynamic processing and applies physical constraints. Evaluation stores named-field metrics, diagnostics, slices, volume summaries, and where available aligned baseline/hybrid predictions.

The experiment registry exposes module-backed `run-turbulence-baseline` and `run-turbulence-hybrid` jobs. It also exposes published FNO, TFNO, U-Net, and ConvNext U-Net anchors. Published VRMSE anchors are long-horizon context; they are not direct substitutes for the notebook model's MSE/relative-L2 tensors.

## MHD forecasting

Dataset configuration is `MHD_64.yaml`. The model state names density, velocity, and magnetic components and derives velocity/magnetic magnitudes. Classical prediction uses a residual 3D forecaster. The hybrid stack includes conservative transport state construction, induction processing, joint correction, and spectral divergence-free projection. Diagnostics include magnetic divergence proxies in addition to ordinary field errors.

Registered entry points are `run-mhd-baseline` and `run-mhd-hybrid`, with the same published Well baseline families kept as separately labeled reference runs.

## Scientific modeling and planning

`scienceagentv1.ipynb` explores model-family routing for scientific problems, including PINN/FNO/Hamiltonian/Lagrangian-style experts and critic-based acceptance. The current shared implementation foundation is the canonical state-space package: ontology, planning episodes, source-truth reconciliation, reducers, tensorization, and registry export. This stream is less consolidated into a standalone service than Physics-AI or transformer evaluation.

## Transformer lab

The transformer program spans data acquisition through post-training:

- repository-local and streamed FineWeb-Edu corpus assembly;
- contamination checks and phase-weighted corpora;
- SentencePiece training and token-array construction;
- a decoder-only model with RMSNorm, RoPE, attention, SwiGLU, and optional MoE;
- single-process and FSDP training/checkpointing;
- instruction/preference/reward post-training utilities;
- checkpoint smoke tests, generation, next-token, cloze, and sentence suites;
- saved traces and architecture/geometry inspection in the frontend.

`ArcPengDensev0.ipynb` is the named 300M dense FineWeb baseline run. `dense_eval.ipynb` and `posttrain_eval.ipynb` focus on checkpoint behavior. The persistent server uses `scripts/serve_model_eval.py`; batch validation uses the registered Slurm evaluation scripts.

## State-space SLM

This program builds a roughly 300M-class hybrid language model around resident state-space layers, local grouped-query attention, graph-conditioned state, and optional MoE. It includes a Triton fused forward/backward implementation with a PyTorch reference path, explicit graph write policy, staged training configuration, FSDP support, checkpoint bundles, and StateBench tasks. Debug Slurm variants isolate attention-only, SSM-only, checkpointing, and throughput behavior.

The checkpoint tree is large because it retains multiple periodic and debug snapshots. The model source remains small; the artifacts are reproducibility evidence and restart material.

## SSPM and state-processing research

The SSPM notebook family covers sparse/state-processing execution, kernels, libraries, and a family-aware GPU runtime. Associated artifact sets compare SSPM with pandas, SQLite, object loops, and PyTorch variants across scale and adversarial workloads. Result classes include application dashboards, alpha/work traces, stabilization runs, caveat exploitation, multi-GPU sharding, and full-system diagnostics.

Treat these results as a separate experimental corpus. They inform the canonical state-space decomposition but are not part of the transformer or Physics-AI production runtime.

## Notebook-to-module maturity

| Maturity | Streams |
| --- | --- |
| Module-backed and registry-driven | Physics-AI, transformer eval/control |
| Module-backed training with notebook orchestration | Transformer lab, state-space SLM |
| Shared primitives exist; workflow remains notebook-led | Scientific agent/planning |
| Primarily notebook/report/artifact-led | SSPM, SPOS/SPUR/SSOPU/E2A |
