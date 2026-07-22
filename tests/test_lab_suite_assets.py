from __future__ import annotations

import json
from pathlib import Path

from mlworkshop_intel.experiment_registry import list_experiments, template_to_experiment_map
from mlworkshop_intel.model_registry import build_registry
from mlworkshop_intel.server_intelligence import parse_sinfo_output, parse_squeue_output
from mlworkshop_intel.slurm_templates import TEMPLATES, render_template


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_server_intelligence_parsers_handle_pipe_tables() -> None:
    sinfo = "PARTITION|AVAIL|NODES|GRES|MEMORY|TIMELIMIT|NODELIST\nocf-hpc|up|2|gpu:a6000:1|515456|08:00:00|corruption\n"
    squeue = "JOBID|ST|PARTITION|TIME|REASON|NODELIST|NAME\n32753|R|ocf-hpc|00:00:23|None|corruption|mlworkshop_model_server\n"

    sinfo_rows = parse_sinfo_output(sinfo)
    squeue_rows = parse_squeue_output(squeue)

    assert sinfo_rows[0].partition == "ocf-hpc"
    assert sinfo_rows[0].memory_mb == 515456
    assert squeue_rows[0].job_id == "32753"
    assert squeue_rows[0].state == "R"


def test_slurm_templates_render_existing_scripts() -> None:
    assert any(template.id == "start-model-server" for template in TEMPLATES)
    assert any(template.id == "interactive-gpu-session" for template in TEMPLATES)
    script = render_template(REPO_ROOT, "start-model-server")
    assert "#SBATCH --job-name=mlworkshop_model_server" in script
    physics_script = render_template(REPO_ROOT, "run-mhd-baseline")
    assert "python scripts/run_physics_experiment.py" in physics_script


def test_experiment_registry_loads_existing_transformer_jobs() -> None:
    experiments = list_experiments()
    mapping = template_to_experiment_map()

    assert any(experiment["id"] == "transformer-model-server" for experiment in experiments)
    assert mapping["start-model-server"] == "transformer-model-server"
    assert mapping["run-training-placeholder"] == "transformer-training-placeholder"


def test_model_registry_returns_base_and_future_slots() -> None:
    registry = build_registry(REPO_ROOT)
    assert registry["active_model_id"]
    assert registry["entries"][0]["status"] == "available"
    assert registry["entries"][1]["status"] == "planned"


def test_eval_suite_definition_schema_is_available() -> None:
    path = REPO_ROOT / "artifacts" / "eval_suites" / "suite_definitions.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert len(payload["suites"]) >= 6
    assert payload["suites"][0]["prompts"]


def test_geometry_artifact_schema_is_available() -> None:
    path = REPO_ROOT / "artifacts" / "model_geometry" / "sample_geometry.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["exploratory"] is True
    assert len(payload["prompts"]) >= 2
    assert payload["prompts"][0]["points"][0]["token"]
