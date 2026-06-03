from __future__ import annotations

import json
from pathlib import Path

from mlworkshop_intel.research_streams import build_research_stream_summary, summarize_notebook


def write_notebook(path: Path, *, with_outputs: bool = False) -> None:
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "source": ["# Test Notebook\n", "Research notes."],
                    },
                    {
                        "cell_type": "code",
                        "source": ["CONFIG = 'MHD_64.yaml'\n", "print('safe metadata only')"],
                        "outputs": [{"output_type": "stream", "text": "do not ingest"}] if with_outputs else [],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )


def test_notebook_summary_metadata_only(tmp_path: Path) -> None:
    notebook = tmp_path / "MHD_64.ipynb"
    write_notebook(notebook, with_outputs=True)

    summary = summarize_notebook(notebook, repo_root=tmp_path)

    assert summary.title == "Test Notebook"
    assert summary.markdown_cell_count == 1
    assert summary.code_cell_count == 1
    assert summary.outputs_present is True
    assert "MHD_64.yaml" in summary.referenced_configs
    assert any("output contents were not ingested" in warning for warning in summary.warnings)


def test_missing_notebook_warns_without_crashing(tmp_path: Path) -> None:
    summary = summarize_notebook(tmp_path / "missing.ipynb", repo_root=tmp_path)

    assert summary.title is None
    assert summary.warnings == ["Notebook missing."]


def test_stream_registry_includes_four_streams_and_configs(tmp_path: Path) -> None:
    for notebook in ("transformer.ipynb", "turbulence.ipynb", "MHD_64.ipynb", "scienceagentv1.ipynb"):
        write_notebook(tmp_path / notebook)
    (tmp_path / "arcticpenguin.slurm").write_text("#SBATCH --job-name=arcticpenguin\n", encoding="utf-8")
    (tmp_path / "turbulence_gravity_cooling.yaml").write_text("dataset_name: turbulence\n", encoding="utf-8")
    (tmp_path / "MHD_64.yaml").write_text("dataset_name: MHD_64\n", encoding="utf-8")

    summary = build_research_stream_summary(tmp_path)
    stream_ids = {stream.id for stream in summary.streams}

    assert {
        "transformer_systems",
        "turbulence_forecasting",
        "mhd_hybrid_pinn",
        "scientific_modeling_agent",
    } == stream_ids
    assert summary.safety["metadata_only"] is True
    assert summary.safety["notebook_outputs_ingested"] is False
    assert next(stream for stream in summary.streams if stream.id == "mhd_hybrid_pinn").config_files == ["MHD_64.yaml"]
