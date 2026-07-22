from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from physics_ai.archive_loader import TorchArchiveReader
from physics_ai.numpy_inference import architecture_blocks_from_state_dict, parameter_count_from_state_dict


REPO_ROOT = Path(__file__).resolve().parents[1]
HYBRID_ROOT = REPO_ROOT.parent / "HybridNets"
OUT_DIR = REPO_ROOT / "artifacts" / "physics_ai" / "model_architectures"
MODEL_STATES_DIR = REPO_ROOT / "artifacts" / "physics_ai" / "model_states"


def _state_dict_metadata(path: Path) -> dict[str, object]:
    with TorchArchiveReader(path, as_torch=False) as reader:
        payload = reader._metadata()
    return payload["model_state_dict"]


def _write(name: str, payload: dict[str, object]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _bundle_paths_for_kind(kind: str, dataset: str | None = None) -> dict[str, Path]:
    if kind == "reference":
        root = MODEL_STATES_DIR / (dataset or "")
    elif kind == "classical":
        assert dataset is not None
        root = MODEL_STATES_DIR / "classical_baseline" / dataset
    else:
        assert dataset is not None
        root = MODEL_STATES_DIR / dataset
    return {
        "activations": root / "activations" / "index.json",
        "latent_states": root / "latent_states" / "projection_data.json",
        "rollout_hidden_trajectory": root / "hidden_rollouts" / "trajectory.json",
        "correction_field": root / "correction_fields" / "summary.json",
    }


def _availability_from_payload(payload: dict[str, Any] | None, fallback_reason: str) -> dict[str, object]:
    if payload is None:
        return {"available": False, "reason": fallback_reason}
    if isinstance(payload.get("available"), bool):
        return {"available": payload["available"], "reason": payload.get("reason")}
    return {"available": True, "reason": None}


def _introspection_exports(kind: str, dataset: str | None = None) -> dict[str, object]:
    blocked_reason = "Export infrastructure exists in scripts/export_physics_model_states.py, but checkpoint replay is blocked on this host."
    if kind in {"classical", "hybrid"} and dataset is not None:
        paths = _bundle_paths_for_kind(kind, dataset)
        return {
            "activation_maps": _availability_from_payload(
                _read_json(paths["activations"]),
                blocked_reason,
            ),
            "latent_states": _availability_from_payload(
                _read_json(paths["latent_states"]),
                blocked_reason,
            ),
            "rollout_hidden_trajectory": _availability_from_payload(
                _read_json(paths["rollout_hidden_trajectory"]),
                blocked_reason,
            ),
            "correction_field": _availability_from_payload(
                _read_json(paths["correction_field"]),
                "Classical baseline has no explicit learned correction branch." if kind == "classical" else blocked_reason,
            ) if kind == "hybrid" else {"available": False, "reason": "Classical baseline has no explicit learned correction branch."},
        }
    return {
        "activation_maps": {"available": False, "reason": blocked_reason if kind in {"classical", "hybrid"} else "Reference-only model has no local checkpoint replay export."},
        "latent_states": {"available": False, "reason": blocked_reason if kind in {"classical", "hybrid"} else "Reference-only model has no local latent export."},
        "rollout_hidden_trajectory": {"available": False, "reason": blocked_reason if kind in {"classical", "hybrid"} else "Reference-only model has no local rollout export."},
        "correction_field": {"available": kind == "hybrid", "reason": None if kind == "hybrid" else "Classical baseline has no explicit learned correction branch."},
    }


def _latent_geometry(representation: str, kind: str, dataset: str | None = None) -> dict[str, object]:
    blocked_reason = "Replay/export path exists, but hidden-state projection generation is blocked on this host."
    if kind in {"classical", "hybrid"} and dataset is not None:
        paths = _bundle_paths_for_kind(kind, dataset)
        payload = _read_json(paths["latent_states"])
        if payload is not None and payload.get("available") is True:
            return {
                "representation": representation,
                "available": True,
                "reason": None,
                "projection_method": payload.get("projection_method"),
            }
    return {
        "representation": representation,
        "available": False,
        "reason": blocked_reason if kind in {"classical", "hybrid"} else "External benchmark models are reference-only in ML Workshop.",
    }


def main() -> None:
    turb_classical = _state_dict_metadata(HYBRID_ROOT / "notebooks" / "logs" / "best_tgc_model.pt")
    turb_hybrid = _state_dict_metadata(HYBRID_ROOT / "notebooks" / "logs" / "best_composite_hybrid_pinn_tgc_model.pt")
    mhd_classical = _state_dict_metadata(HYBRID_ROOT / "notebooks_mhd64" / "checkpoints" / "best_mhd_classical_model.pt")
    mhd_hybrid = _state_dict_metadata(HYBRID_ROOT / "notebooks_mhd64" / "checkpoints" / "best_mhd_hybrid_model.pt")

    _write(
        "classical_baseline.json",
        {
            "model_id": "classical_baseline",
            "title": "Notebook Classical Baselines",
            "source": "HybridNets notebook checkpoints",
            "reference_only": False,
            "state_bundle_paths": {
                "turbulence_gravity_cooling": "artifacts/physics_ai/model_states/classical_baseline/turbulence_gravity_cooling/manifest.json",
                "MHD_64": "artifacts/physics_ai/model_states/classical_baseline/MHD_64/manifest.json",
            },
            "variants": [
                {
                    "dataset": "turbulence_gravity_cooling",
                    "graph_path": "artifacts/physics_ai/model_graphs/classical_baseline__turbulence_gravity_cooling.json",
                    "model_name": "TGCForecaster3D",
                    "parameter_count": parameter_count_from_state_dict(turb_classical),
                    "input_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
                    "output_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
                    "operator_flow": [
                        {"stage": "Input field stack", "role": "current primitive field state enters the operator"},
                        {"stage": "Conv stem", "role": "lift local field neighborhoods into hidden channels"},
                        {"stage": "Residual transport stack", "role": "learn local next-step correction without explicit physics term"},
                        {"stage": "Residual output", "role": "add forecast delta back to the input state"},
                    ],
                    "physics_constraints": [
                        {"name": "implicit locality prior", "entry_point": "conv kernels", "effect": "local inductive bias only", "status": "weak"},
                    ],
                    "correction_path": {
                        "type": "residual_forecast",
                        "description": "The model predicts a full residual update to the field state, not a physics-partitioned correction branch.",
                    },
                    "latent_geometry": _latent_geometry("hidden conv channels", "classical", "turbulence_gravity_cooling"),
                    "introspection_exports": _introspection_exports("classical", "turbulence_gravity_cooling"),
                    "failure_hypotheses": [
                        "No explicit mechanism for preserving long-horizon physical invariants.",
                        "Residual stack can fit local dynamics but provides weak control over rollout stability.",
                    ],
                    "blocks": architecture_blocks_from_state_dict(turb_classical, "notebook_classical_turbulence"),
                    "limitations": ["Purely data-driven residual forecast.", "No explicit physics penalty heads."],
                },
                {
                    "dataset": "MHD_64",
                    "graph_path": "artifacts/physics_ai/model_graphs/classical_baseline__MHD_64.json",
                    "model_name": "MHDClassicalForecaster3D",
                    "parameter_count": parameter_count_from_state_dict(mhd_classical),
                    "input_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
                    "output_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
                    "operator_flow": [
                        {"stage": "Primitive MHD input", "role": "rho, B, and velocity state enters the network"},
                        {"stage": "Residual transport CNN", "role": "predict next-step field update directly"},
                        {"stage": "Residual output", "role": "apply learned delta to the full primitive state"},
                    ],
                    "physics_constraints": [
                        {"name": "inductive locality", "entry_point": "conv kernels", "effect": "local pattern prior only", "status": "weak"},
                    ],
                    "correction_path": {
                        "type": "residual_forecast",
                        "description": "The baseline learns a direct next-state correction without explicit divergence or induction submodules.",
                    },
                    "latent_geometry": _latent_geometry("hidden conv channels", "classical", "MHD_64"),
                    "introspection_exports": _introspection_exports("classical", "MHD_64"),
                    "failure_hypotheses": [
                        "Magnetic divergence can drift because no dedicated projection stage is present.",
                        "Transport and induction effects are entangled in a single residual operator.",
                    ],
                    "blocks": architecture_blocks_from_state_dict(mhd_classical, "notebook_classical_mhd"),
                    "limitations": ["No explicit divergence-control head.", "No learned physics residual path."],
                },
            ],
        },
    )

    _write(
        "turbulence_hybrid.json",
        {
            "model_id": "turbulence_hybrid",
            "title": "CompositeHybridPINN3D",
            "dataset": "turbulence_gravity_cooling",
            "graph_path": "artifacts/physics_ai/model_graphs/turbulence_hybrid__turbulence_gravity_cooling.json",
            "architecture_truth_path": "artifacts/physics_ai/model_architecture_truth/turbulence_hybrid__turbulence_gravity_cooling.json",
            "source": "HybridNets notebook checkpoint",
            "reference_only": False,
            "state_bundle_path": "artifacts/physics_ai/model_states/turbulence_hybrid/manifest.json",
            "parameter_count": parameter_count_from_state_dict(turb_hybrid),
            "input_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z", "constants"],
            "output_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
            "physics_loss_connections": ["pressure correction", "equation-of-state coupling", "field-wise residual supervision"],
            "operator_flow": [
                {"stage": "Field + constants input", "role": "primitive fields and conditioning scalars enter together"},
                {"stage": "Flow backbone", "role": "predict latent transport corrections for density, temperature, and velocity"},
                {"stage": "Pressure head", "role": "inject equation-of-state aware correction into pressure space"},
                {"stage": "Hybrid output", "role": "recompose corrected primitive forecast"},
            ],
            "physics_constraints": [
                {"name": "pressure correction", "entry_point": "pressure_head", "effect": "pressure updated through constrained latent path", "status": "active"},
                {"name": "EOS coupling", "entry_point": "log_eos_alpha", "effect": "thermodynamic consistency proxy", "status": "active"},
            ],
            "correction_path": {
                "type": "classical_plus_learned_hybrid_correction",
                "description": "The operator first forms a learned flow correction, then applies a pressure-specific physics-linked correction before recomposing the state.",
            },
            "latent_geometry": _latent_geometry("flow backbone hidden channels + pressure correction latent", "hybrid", "turbulence_hybrid"),
            "introspection_exports": _introspection_exports("hybrid", "turbulence_hybrid"),
            "failure_hypotheses": [
                "Pressure can improve while velocity or structure preservation still degrades over rollout.",
                "Hybrid correction may overfit short-horizon field consistency without stabilizing long-horizon transport.",
            ],
            "blocks": architecture_blocks_from_state_dict(turb_hybrid, "hybrid_turbulence"),
            "notes": ["Checkpoint metadata read directly from notebook artifact.", "Trace/export infrastructure is wired to real model-state bundles when those exports exist."],
        },
    )

    _write(
        "mhd_hybrid.json",
        {
            "model_id": "mhd_hybrid",
            "title": "CompositeHybridMHDPINN3D",
            "dataset": "MHD_64",
            "graph_path": "artifacts/physics_ai/model_graphs/mhd_hybrid__MHD_64.json",
            "architecture_truth_path": "artifacts/physics_ai/model_architecture_truth/mhd_hybrid__MHD_64.json",
            "source": "HybridNets notebook checkpoint",
            "reference_only": False,
            "state_bundle_path": "artifacts/physics_ai/model_states/mhd_hybrid/manifest.json",
            "parameter_count": parameter_count_from_state_dict(mhd_hybrid),
            "input_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z", "constants"],
            "output_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
            "physics_loss_connections": ["transport backbone", "induction head", "divergence-free projection", "joint corrector residual path"],
            "operator_flow": [
                {"stage": "Primitive MHD + constants", "role": "rho, B, v, and conditioning scalars enter the operator"},
                {"stage": "Transport backbone", "role": "advance density and momentum channels"},
                {"stage": "Induction head", "role": "update magnetic field through a dedicated branch"},
                {"stage": "Divergence-free projection", "role": "project magnetic output back toward physically valid field space"},
                {"stage": "Joint corrector", "role": "apply residual cleanup across the recomposed primitive state"},
            ],
            "physics_constraints": [
                {"name": "transport factorization", "entry_point": "transport_backbone", "effect": "separates flow transport from magnetic update", "status": "active"},
                {"name": "induction branch", "entry_point": "induction_head", "effect": "dedicated magnetic update path", "status": "active"},
                {"name": "divergence-free projection", "entry_point": "spectral projection", "effect": "suppresses non-physical magnetic divergence", "status": "active"},
            ],
            "correction_path": {
                "type": "transport_then_projection_then_joint_correction",
                "description": "The hybrid MHD model decomposes transport and induction, then uses a divergence-cleanup stage before a residual corrector refines the final field.",
            },
            "latent_geometry": _latent_geometry("transport latent, induction latent, and post-projection corrected state", "hybrid", "mhd_hybrid"),
            "introspection_exports": _introspection_exports("hybrid", "mhd_hybrid"),
            "failure_hypotheses": [
                "Short-horizon gains can be offset by divergence drift if projection and correction do not hold over rollout.",
                "Joint corrector may suppress local error while long-horizon magnetic instability still accumulates.",
            ],
            "blocks": architecture_blocks_from_state_dict(mhd_hybrid, "hybrid_mhd"),
            "notes": ["Checkpoint metadata read directly from notebook artifact.", "The magnetic field path includes an explicit divergence-free projection stage."],
        },
    )

    for name, title, notes in [
        ("fno.json", "Fourier Neural Operator", ["Published/reference-only architecture summary for The Well benchmarks."]),
        ("tfno.json", "Tensorized Fourier Neural Operator", ["Published/reference-only architecture summary for The Well benchmarks."]),
        ("unet.json", "ConvNext U-Net", ["Published/reference-only architecture summary for The Well benchmarks."]),
    ]:
        _write(
            name,
            {
                "model_id": name.replace(".json", ""),
                "title": title,
                "reference_only": True,
                "state_bundle_path": f"artifacts/physics_ai/model_states/{name.replace('.json', '')}/manifest.json",
                "parameter_count": None,
                "input_fields": ["dataset-dependent field stack"],
                "output_fields": ["forecast field stack"],
                "blocks": [
                    {"id": "encoder", "label": "Encoder", "role": "hierarchical feature extraction"},
                    {"id": "core", "label": "Spectral / bottleneck core", "role": "global field mixing"},
                    {"id": "decoder", "label": "Decoder", "role": "field reconstruction"},
                ],
                "operator_flow": [
                    {"stage": "Input field stack", "role": "dataset-dependent field state"},
                    {"stage": "Operator core", "role": "published benchmark operator path"},
                    {"stage": "Forecast output", "role": "reference-only benchmark forecast"},
                ],
                "physics_constraints": [],
                "correction_path": {
                    "type": "reference_only",
                    "description": "Published benchmark architecture reference; no local checkpoint or activation export is present in this repo.",
                },
                "latent_geometry": {
                    "representation": "benchmark-dependent latent",
                    "available": False,
                    "reason": "External benchmark models are reference-only in ML Workshop.",
                },
                "introspection_exports": _introspection_exports("reference"),
                "failure_hypotheses": [
                    "Reference-only architecture summary. Failure analysis must come from published metrics, not local activations.",
                ],
                "notes": notes,
            },
        )


if __name__ == "__main__":
    main()
