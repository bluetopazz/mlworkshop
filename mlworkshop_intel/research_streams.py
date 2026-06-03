from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal


StreamStatus = Literal[
    "active_remote_training",
    "notebook_research_stream",
    "prototype",
    "needs_review",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class NotebookSummary:
    path: str
    title: str | None
    headings: list[str] = field(default_factory=list)
    markdown_cell_count: int = 0
    code_cell_count: int = 0
    outputs_present: bool = False
    referenced_configs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ResearchStream:
    id: str
    name: str
    status: StreamStatus
    core_question: str
    source_files: list[str]
    notebook: NotebookSummary | None
    config_files: list[str]
    model_families: list[str]
    physics_constraints: list[str]
    diagnostics: list[str]
    artifacts: list[str]
    risks: list[str]
    next_actions: list[str]
    maturity: str


@dataclass
class ResearchStreamSummary:
    generated_at: str
    repo_root: str
    streams: list[ResearchStream]
    warnings: list[str]
    safety: dict[str, bool | str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STREAM_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "transformer_systems",
        "name": "Transformer Training",
        "status": "active_remote_training",
        "core_question": "How does a locally built decoder-only transformer behave across tokenization, FSDP training, metrics, and post-run evaluation?",
        "source_files": [
            "transformer.ipynb",
            "transformer_experiment_plan.md",
            "transformer_review.md",
            "arcticpenguin.slurm",
            "transformer_lab/",
            "hpc_sync/",
        ],
        "notebook_path": "transformer.ipynb",
        "config_files": ["arcticpenguin.slurm"],
        "model_families": ["decoder-only transformer", "FSDP distributed training", "post-training scaffold"],
        "physics_constraints": [],
        "diagnostics": ["train loss", "validation loss", "gradient norm", "learning rate", "tokens/sec", "memory"],
        "artifacts": ["hpc_sync/", "artifacts_transformer/imports/latest_summary.json"],
        "risks": [
            "Remote Slurm run is only visible through manually copied artifacts.",
            "Post-run evaluation should not begin before checkpoint integrity is confirmed.",
        ],
        "next_actions": [
            "Keep manual hpc_sync snapshots fresh while the run continues.",
            "Prepare broad educational, repo science, systems LM, and instruction eval slices.",
        ],
        "maturity": "active training observability",
    },
    {
        "id": "turbulence_forecasting",
        "name": "Turbulence / Scientific Forecasting",
        "status": "notebook_research_stream",
        "core_question": "Can scientific forecasting models preserve interpretable 3D field structure better than generic tensor predictors?",
        "source_files": ["turbulence.ipynb", "turbulence_gravity_cooling.yaml"],
        "notebook_path": "turbulence.ipynb",
        "config_files": ["turbulence_gravity_cooling.yaml"],
        "model_families": ["classical forecaster", "composite hybrid PINN-style forecaster"],
        "physics_constraints": ["named field semantics", "flow-aware penalties", "structure-aware loss terms"],
        "diagnostics": ["field-level errors", "visual sample audits", "classical vs hybrid metrics"],
        "artifacts": ["notebook-local outputs only; do not ingest outputs by default"],
        "risks": [
            "Notebook outputs can be large and should remain metadata-only in the cockpit.",
            "Physics penalties are research scaffolds, not a full solver guarantee.",
        ],
        "next_actions": [
            "Extract model/loss/evaluation definitions into importable modules after the intelligence surface stabilizes.",
            "Define reusable comparison reports for classical vs hybrid runs.",
        ],
        "maturity": "exploratory notebook with strong research identity",
    },
    {
        "id": "mhd_hybrid_pinn",
        "name": "MHD / Hybrid PINN-Style Modeling",
        "status": "notebook_research_stream",
        "core_question": "How far can hybrid PINN-style regularization improve MHD forecasting without pretending to be a full physical simulator?",
        "source_files": ["MHD_64.ipynb", "MHD_64.yaml"],
        "notebook_path": "MHD_64.ipynb",
        "config_files": ["MHD_64.yaml"],
        "model_families": ["MHD forecaster", "hybrid MHD PINN-style model"],
        "physics_constraints": ["divergence penalty", "induction-like residual", "density/velocity/magnetic field semantics"],
        "diagnostics": ["component metrics", "physics residual audit", "hybrid-vs-classical comparison"],
        "artifacts": ["notebook-local outputs only; do not ingest outputs by default"],
        "risks": [
            "Hybrid constraints are approximate and should be labeled as physics-inspired.",
            "A dashboard should not imply solver-grade validation before deeper numerical checks.",
        ],
        "next_actions": [
            "Create a concise MHD model card with variables, constraints, losses, and failure modes.",
            "Add benchmark-ready summary artifacts after notebook evaluation cells are stabilized.",
        ],
        "maturity": "physics-aware notebook research stream",
    },
    {
        "id": "scientific_modeling_agent",
        "name": "Agentic Scientific Modeling",
        "status": "prototype",
        "core_question": "Can a bounded agent route scientific modeling problems among expert families using structure-aware criteria?",
        "source_files": ["scienceagentv1.ipynb", "agents.md"],
        "notebook_path": "scienceagentv1.ipynb",
        "config_files": [],
        "model_families": ["PINN", "FNO", "HNN", "LNN", "critic-guided model selection"],
        "physics_constraints": ["PDE/ODE problem framing", "expert-family inductive biases", "scientific acceptance criteria"],
        "diagnostics": ["critic score", "domain-specific metrics", "accept/reject decision traces"],
        "artifacts": ["notebook-local prototypes only"],
        "risks": [
            "Agentic routing must stay bounded and evidence-based.",
            "Prototype should not be mistaken for autonomous scientific discovery.",
        ],
        "next_actions": [
            "Convert expert registry and critic criteria into a small importable module.",
            "Define controlled benchmark problems for model-family routing.",
        ],
        "maturity": "notebook-contained prototype",
    },
]


def _read_notebook(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _extract_headings(markdown: str) -> list[str]:
    headings: list[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            if heading:
                headings.append(heading[:180])
    return headings


def summarize_notebook(path: Path | str, *, repo_root: Path | str | None = None) -> NotebookSummary:
    repo_root = Path(repo_root) if repo_root is not None else Path.cwd()
    path = Path(path)
    display_path = str(path.relative_to(repo_root)) if path.is_relative_to(repo_root) else str(path)
    summary = NotebookSummary(path=display_path, title=None)
    if not path.exists():
        summary.warnings.append("Notebook missing.")
        return summary

    payload = _read_notebook(path)
    if payload is None:
        summary.warnings.append("Notebook could not be parsed as JSON.")
        return summary

    cells = payload.get("cells")
    if not isinstance(cells, list):
        summary.warnings.append("Notebook has no cells list.")
        return summary

    referenced_configs: set[str] = set()
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        cell_type = cell.get("cell_type")
        source = cell.get("source", [])
        text = "".join(source) if isinstance(source, list) else str(source)
        if cell_type == "markdown":
            summary.markdown_cell_count += 1
            summary.headings.extend(_extract_headings(text))
        elif cell_type == "code":
            summary.code_cell_count += 1
            outputs = cell.get("outputs")
            if isinstance(outputs, list) and outputs:
                summary.outputs_present = True
            for token in ("MHD_64.yaml", "turbulence_gravity_cooling.yaml", "arcticpenguin.slurm"):
                if token in text:
                    referenced_configs.add(token)

    summary.headings = summary.headings[:24]
    summary.title = summary.headings[0] if summary.headings else path.stem
    summary.referenced_configs = sorted(referenced_configs)
    if summary.outputs_present:
        summary.warnings.append("Notebook outputs detected; output contents were not ingested.")
    return summary


def build_research_stream_summary(repo_root: Path | str) -> ResearchStreamSummary:
    repo_root = Path(repo_root)
    warnings: list[str] = []
    streams: list[ResearchStream] = []

    for item in STREAM_REGISTRY:
        notebook_path = repo_root / item["notebook_path"]
        notebook = summarize_notebook(notebook_path, repo_root=repo_root)
        missing_configs = [config for config in item["config_files"] if not (repo_root / config).exists()]
        if notebook.warnings:
            warnings.extend(f"{item['id']}: {warning}" for warning in notebook.warnings)
        if missing_configs:
            warnings.append(f"{item['id']}: missing config file(s): {', '.join(missing_configs)}")

        streams.append(
            ResearchStream(
                id=item["id"],
                name=item["name"],
                status=item["status"],
                core_question=item["core_question"],
                source_files=item["source_files"],
                notebook=notebook,
                config_files=[config for config in item["config_files"] if (repo_root / config).exists()],
                model_families=item["model_families"],
                physics_constraints=item["physics_constraints"],
                diagnostics=item["diagnostics"],
                artifacts=item["artifacts"],
                risks=item["risks"],
                next_actions=item["next_actions"],
                maturity=item["maturity"],
            )
        )

    return ResearchStreamSummary(
        generated_at=utc_now().isoformat(),
        repo_root=str(repo_root),
        streams=streams,
        warnings=warnings,
        safety={
            "metadata_only": True,
            "notebook_outputs_ingested": False,
            "checkpoint_download_disabled": True,
            "remote_job_control_disabled": True,
            "mode": "repo-local research metadata and manually synced run artifacts only",
        },
    )


def summary_to_json(summary: ResearchStreamSummary) -> str:
    return json.dumps(summary.to_dict(), indent=2, sort_keys=True)
