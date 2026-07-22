# ML Workshop Neural Microscope Specification

Date: June 12, 2026

## Purpose

This document defines the next observability contract for ML Workshop architecture introspection. The target is not a prettier architecture room. The target is a computational microscope for neural systems.

Current implementation anchors:

- [frontend/src/components/NeuralArchitectureCinema.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/NeuralArchitectureCinema.tsx)
- [frontend/src/components/PhysicsAiWorkbench.tsx](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/components/PhysicsAiWorkbench.tsx)
- [frontend/src/lib/physicsAi.ts](/home/b/bl/bluetopazzz/mlworkshop/frontend/src/lib/physicsAi.ts)
- [physics_ai/inference_models.py](/home/b/bl/bluetopazzz/mlworkshop/physics_ai/inference_models.py)
- [scripts/export_physics_architectures.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_architectures.py)
- [scripts/export_physics_model_states.py](/home/b/bl/bluetopazzz/mlworkshop/scripts/export_physics_model_states.py)

## Layer 1: Structural Observability

Questions:

- What modules actually exist?
- How are tensors routed?
- Where are residual routes and physics branches?
- What are the tensor shapes through the stack?

Required exports:

- traced module graph
- input and output shapes per layer
- branch and skip-connection edges
- receptive-field and kernel metadata where applicable
- parameter counts and density summaries

Frontend requirements:

- distinguish conceptual stages from traced modules
- show learned path, correction path, and constraint path with distinct semantics
- support semantic zoom from collapsed block groups to expanded module nodes

## Layer 2: Dynamic Observability

Questions:

- How do activations move through the network?
- Where do corrections emerge?
- How does latent drift evolve across rollout time?
- When do constraints activate?

Required exports:

- timestep-indexed activation traces from real forward hooks
- latent trajectory projections
- correction branch activations
- constraint and projection activation summaries
- entropy or intensity proxies where available

Frontend requirements:

- animate activation transport using real layer identities
- scrub by timestep and rollout stage
- sync activation views with comparison/rollout controls

## Layer 3: Failure Observability

Questions:

- Where do instabilities originate?
- Which paths saturate or die?
- Where do activations explode?
- Which branches stop helping?

Required exports:

- failure-tagged layer summaries
- instability onset markers by timestep
- dead/saturated activation indicators
- correction collapse and divergence escalation indicators
- attribution-ready failure references back to run and artifact ids

Frontend requirements:

- highlight failure origin, not just final error
- support branch-level warnings and timeline-aligned failure playback

## Layer 4: Geometric Observability

Questions:

- What manifold is the model forming?
- How do hidden states compress or diverge?
- What are the eigenspectra and curvature proxies?
- How does topology change over rollout?

Required exports:

- PCA, spectral, and optional UMAP projections
- singular-value or variance summaries where feasible
- latent cluster transitions over time
- topology and curvature proxies tied to real states

Frontend requirements:

- animate manifold evolution across rollout steps
- cross-link manifold points to rollout frames and activation states

## Data Contract Requirements

Needed backend artifact families:

- `artifacts/physics_ai/model_architecture_truth/`
- `artifacts/physics_ai/model_states/*/activations/`
- `artifacts/physics_ai/model_states/*/hidden_rollouts/`
- `artifacts/physics_ai/model_states/*/latent_states/`
- `artifacts/physics_ai/model_states/*/constraint_metrics/`
- `artifacts/physics_ai/model_graphs/`

Each exported node should be attributable to:

- model id
- dataset or scenario
- run id where applicable
- layer or block id
- timestep or rollout stage
- truth source

## Layout and Rendering Constraints

The microscope must not regress into overlapping cards or unreadable graphs.

Required layout properties:

- hierarchical DAG or ELK/Dagre-class layout
- collision avoidance
- semantic grouping for repeated residual stacks
- zoom-aware labels
- responsive degradation for narrow viewports

## Acceptance Criteria

The next architecture pass is complete only if the user can answer four classes of questions without reading source code:

1. Structure: what the model is made of
2. Dynamics: how information propagates
3. Failure: where instability begins
4. Geometry: what representation the model is forming

If the room still behaves like architecture cards plus metadata, it has not met this spec.
