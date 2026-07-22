# ML Workshop

ML Workshop is the public map and read-only research console for Ronnie's
scientific machine-learning work. It connects three bounded research streams:

1. transformer and state-space language-model systems;
2. turbulence and magnetohydrodynamics scientific ML;
3. state-native scientific inquiry.

The implementation repositories are private while dataset licensing, claims,
and reproducibility boundaries are audited. This repository retains public-safe
documentation and observability surfaces; it is not a remote execution service.

## Research repositories

See [RESEARCH_REPOSITORIES.md](RESEARCH_REPOSITORIES.md) for ownership,
provenance, and publication status. Shared machine-readable contracts live in
`contracts/`.

## Safety boundary

All mutating API routes are disabled unless the server has
`MLWORKSHOP_LOCAL_MUTATION_TOKEN` and the request provides the same value as a
Bearer token. Public deployments should leave this variable unset. Cluster work
is submitted through the governed compute-fabric controller and Slurm, never by
an anonymous browser request.

## Historical material

The repository still contains notebooks, source, and reports from before the
split so prior work remains auditable. Those paths are historical inputs, not
the canonical owner of new experiments. New runtime work belongs in the split
repositories listed above.

## Current correction

The historical two-rank StateSpaceSLM run did not synchronize model gradients.
The saved rank-zero checkpoint is a coherent single-GPU lineage, but its prior
token counter was doubled. Continuation work therefore runs on one GPU and
reports checkpoint-effective tokens separately from aggregate hardware work.
