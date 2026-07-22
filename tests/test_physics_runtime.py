from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mlworkshop_intel.experiment_registry import template_to_experiment_map
from mlworkshop_intel.physics_registry import get_physics_experiment, list_physics_datasets, list_physics_experiments
from mlworkshop_intel.physics_runtime import audit_physics_data, create_comparison, get_comparison, launch_run, render_launch_config
from physics_ai.datasets.well_base import load_quartet_visualization_source, read_canonical_sample, write_canonical_sample
from physics_ai.evaluators.visualization_summary import build_visualization_summary


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_physics_dataset_schema_parsing_uses_repo_yaml_files() -> None:
    datasets = list_physics_datasets(REPO_ROOT)
    ids = {dataset["dataset_id"] for dataset in datasets}

    assert ids == {"MHD_64", "turbulence_gravity_cooling"}
    mhd = next(dataset for dataset in datasets if dataset["dataset_id"] == "MHD_64")
    assert mhd["dimensionality"] == 3
    assert "magnetic_field_x" in mhd["vector_fields"]


def test_canonical_sample_roundtrip_and_visualization_artifacts(tmp_path: Path) -> None:
    traj = np.arange(4 * 8 * 8 * 8, dtype=np.float32).reshape(4, 8, 8, 8)
    npz_path = tmp_path / "quartet_density_test.npz"
    np.savez(npz_path, traj=traj, meta_json=json.dumps({"field_name": "density", "source": "test"}))

    sample = load_quartet_visualization_source(npz_path, dataset_id="MHD_64")
    sample_path = tmp_path / "canonical.json"
    write_canonical_sample(sample_path, sample)
    restored = read_canonical_sample(sample_path)
    visualizations = build_visualization_summary(npz_path, tmp_path / "visuals", dataset_id="MHD_64")

    assert restored.field == "density"
    assert len(restored.frames) == 4
    assert len(visualizations) == 2
    assert visualizations[0].kind == "slice_grid"
    assert visualizations[1].kind == "volume_points"


def test_physics_registry_and_template_mapping_include_core_experiments() -> None:
    experiments = list_physics_experiments()
    mapping = template_to_experiment_map()

    assert any(experiment["id"] == "run-turbulence-hybrid" for experiment in experiments)
    assert get_physics_experiment("run-mhd-baseline") is not None
    assert mapping["start-physics-worker"] == "start-physics-server"
    assert mapping["run-mhd-hybrid"] == "run-mhd-hybrid"


def test_published_baseline_run_writes_manifest_report_and_comparison(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "runtime").mkdir(parents=True, exist_ok=True)
    first = launch_run("run-mhd-64-fno", repo_root=tmp_path)
    second = launch_run("run-mhd-64-unet", repo_root=tmp_path)
    comparison = create_comparison("MHD_64", first["run_id"], second["run_id"], repo_root=tmp_path)
    restored = get_comparison(comparison["comparison_id"], repo_root=tmp_path)

    manifest_path = tmp_path / first["artifact_paths"]["manifest"]
    report_path = tmp_path / first["artifact_paths"]["report"]
    visualizations_path = tmp_path / first["artifact_paths"]["visualizations"]

    assert manifest_path.exists()
    assert report_path.exists()
    assert visualizations_path.exists()
    assert restored is not None
    assert restored["dataset_id"] == "MHD_64"
    assert "published_vrmse" in json.dumps(restored)


def test_comparison_summary_artifacts_are_written(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "runtime").mkdir(parents=True, exist_ok=True)
    classical = launch_run("run-mhd-baseline", repo_root=tmp_path)
    hybrid = launch_run("run-mhd-hybrid", repo_root=tmp_path)
    external = launch_run("run-mhd-64-fno", repo_root=tmp_path)
    comparison = create_comparison("MHD_64", classical["run_id"], hybrid["run_id"], tertiary_run_id=external["run_id"], repo_root=tmp_path)

    latest_path = tmp_path / "artifacts" / "physics_ai" / "comparisons" / "MHD_64_latest.json"

    assert latest_path.exists()
    assert comparison["classical_run"]["run_id"] == classical["run_id"]
    assert comparison["physics_nn_run"]["run_id"] == hybrid["run_id"]
    assert "per_field_metrics" in comparison
    assert "winner_summary" in comparison


def test_audit_payload_reports_truthful_missing_prediction_state(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "runtime").mkdir(parents=True, exist_ok=True)
    launch_run("run-mhd-64-fno", repo_root=tmp_path)
    audit = audit_physics_data(repo_root=tmp_path)

    audit_path = tmp_path / "artifacts" / "physics_ai" / "physics_ai_data_audit.json"
    assert audit_path.exists()
    assert audit["frontend_panel_status"]["comparison_room"]["classical_panel"] == "empty_due_to_missing_prediction_artifacts"


def test_render_launch_config_and_run_bundle_include_v2_contract_fields(tmp_path: Path) -> None:
    preview = render_launch_config(
        "run-mhd-baseline",
        resource_preset="quick_debug",
        resource_overrides={"gpu_count": 1, "cpus": 2, "memory_gb": 16, "time_limit": "00:20:00"},
    )
    assert preview["resources"]["gpu_count"] == 1
    assert "dataset: MHD_64" in preview["rendered_yaml"]
    assert preview["launch_mode"] == "managed_worker"
    assert preview["template_id"] == "run-mhd-baseline"

    manifest = launch_run(
        "run-mhd-64-fno",
        resource_preset="quick_debug",
        resource_overrides={"gpu_count": 1, "cpus": 2, "memory_gb": 16, "time_limit": "00:20:00"},
        repo_root=tmp_path,
    )
    assert manifest["comparison_readiness"] == "report_only"
    assert "comparison_bundle" in manifest["artifact_paths"]
    assert "diagnostics" in manifest["artifact_paths"]
    assert "timeseries_metrics" in manifest["artifact_paths"]
    assert manifest["execution_backend"] == "managed_worker"
    assert manifest["source_truth_label"] == "published_benchmark_reference"
    assert manifest["template_id"] == "run-well-fno-baseline"


def test_module_backed_run_records_node_local_execution_contract(tmp_path: Path) -> None:
    (tmp_path / "artifacts" / "runtime").mkdir(parents=True, exist_ok=True)
    manifest = launch_run("run-turbulence-baseline", repo_root=tmp_path, launch_mode="batch_slurm")

    assert manifest["source_type"] == "node_local_module_execution"
    assert manifest["source_truth_label"] == "node_local_module_execution"
    assert manifest["execution_backend"] == "batch_slurm"
    assert manifest["template_id"] == "run-turbulence-baseline"
    assert manifest["artifact_contract_version"] == "v3-node-local"
    assert manifest["execution_metadata"]["worker_action"] == "run-turbulence-baseline"
    assert manifest["execution_metadata"]["artifact_contract_root"] == "artifacts/physics_ai"


def test_architecture_metadata_exports_exist_and_have_core_fields() -> None:
    root = REPO_ROOT / "artifacts" / "physics_ai" / "model_architectures"
    expected = {
        "classical_baseline.json",
        "turbulence_hybrid.json",
        "mhd_hybrid.json",
        "fno.json",
        "tfno.json",
        "unet.json",
    }
    actual = {path.name for path in root.glob("*.json")}
    assert expected.issubset(actual)

    mhd_hybrid = json.loads((root / "mhd_hybrid.json").read_text())
    assert mhd_hybrid["model_id"] == "mhd_hybrid"
    assert isinstance(mhd_hybrid["blocks"], list)
    assert any(block["id"] == "induction_head" for block in mhd_hybrid["blocks"])
    assert mhd_hybrid["state_bundle_path"].endswith("artifacts/physics_ai/model_states/mhd_hybrid/manifest.json")
    assert mhd_hybrid["latent_geometry"]["available"] is True
    assert mhd_hybrid["latent_geometry"]["projection_method"] == "pca_over_trace_stage_statistics"
    assert mhd_hybrid["introspection_exports"]["activation_maps"]["available"] is True


def test_model_state_export_bundles_exist_and_link_core_payloads() -> None:
    root = REPO_ROOT / "artifacts" / "physics_ai" / "model_states"
    manifest_paths = [
        root / "mhd_hybrid" / "manifest.json",
        root / "turbulence_hybrid" / "manifest.json",
        root / "classical_baseline" / "MHD_64" / "manifest.json",
        root / "classical_baseline" / "turbulence_gravity_cooling" / "manifest.json",
        root / "fno" / "manifest.json",
    ]
    for manifest_path in manifest_paths:
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("reference_only") is True:
            assert manifest["paths"] == {}
            continue
        assert set(manifest["paths"]) >= {
            "activations",
            "latent_states",
            "hidden_rollouts",
            "correction_fields",
            "constraint_metrics",
            "failure_modes",
            "phase_space_proxy",
        }
        for relative_path in manifest["paths"].values():
            assert (REPO_ROOT / relative_path).exists()


def test_model_state_payloads_are_honest_and_use_available_repo_evidence() -> None:
    latent = json.loads((REPO_ROOT / "artifacts" / "physics_ai" / "model_states" / "mhd_hybrid" / "latent_states" / "projection_data.json").read_text())
    constraint = json.loads((REPO_ROOT / "artifacts" / "physics_ai" / "model_states" / "mhd_hybrid" / "constraint_metrics" / "summary.json").read_text())
    correction = json.loads((REPO_ROOT / "artifacts" / "physics_ai" / "model_states" / "turbulence_hybrid" / "correction_fields" / "summary.json").read_text())
    activation = json.loads((REPO_ROOT / "artifacts" / "physics_ai" / "model_states" / "turbulence_hybrid" / "activations" / "index.json").read_text())

    assert latent["available"] is True
    assert isinstance(latent["points"], list)
    assert constraint["available"] is True
    assert isinstance(constraint["observables"], list)
    assert correction["available"] is True
    assert correction["kind"] in {"field_level_correction_summary", "checkpoint_aligned_correction_summary"}
    assert activation["available"] is True
    assert isinstance(activation["layers"], list)
    assert len(activation["layers"]) >= 1
    assert activation["table_export"]["available"] is True


def test_research_observatory_bundle_exists_and_links_real_visual_exports() -> None:
    root = REPO_ROOT / "artifacts" / "physics_ai"
    manifests = [
        root / "mhd" / "29ad6d8f0ea768fc" / "research_observatory" / "manifest.json",
        root / "turbulence" / "169098b535563458" / "research_observatory" / "manifest.json",
    ]
    for manifest_path in manifests:
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text())
        assert manifest["available"] is True
        assert set(manifest["paths"]) >= {"tensors", "slices", "rollouts", "latent_geometry", "activations", "topology", "diagnostics", "reports"}
        assert (REPO_ROOT / manifest["paths"]["reports"]["verdict"]).exists()
        first_field = next(iter(manifest["paths"]["slices"].values()))
        assert (REPO_ROOT / first_field["ground_truth"]).exists()
