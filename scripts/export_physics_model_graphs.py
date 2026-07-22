from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE_ROOT = REPO_ROOT / "artifacts" / "physics_ai" / "model_architectures"
STATE_ROOT = REPO_ROOT / "artifacts" / "physics_ai" / "model_states"
OUT_ROOT = REPO_ROOT / "artifacts" / "physics_ai" / "model_graphs"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _graph_path(model_id: str, dataset_id: str | None) -> Path:
    suffix = f"__{dataset_id}" if dataset_id else ""
    return OUT_ROOT / f"{model_id}{suffix}.json"


def _infer_type(label: str, role: str) -> str:
    text = f"{label} {role}".lower()
    if "backbone" in text or "transport" in text:
        return "residual"
    if "projection" in text:
        return "projection"
    if "constraint" in text or "eos" in text or "physics" in text:
        return "constraint"
    if "fourier" in text:
        return "fourier_operator"
    if "latent" in text:
        return "latent"
    if "decoder" in text or "output" in text:
        return "decoder"
    if "correction" in text or "delta" in text:
        return "correction_head"
    if "residual" in text:
        return "residual"
    if "norm" in text:
        return "normalization"
    if "conv" in text or "stem" in text or "head" in text:
        return "conv"
    return "field_branch"


def _positions(count: int, label: str, node_type: str, index: int) -> dict[str, float]:
    y = 0.0
    lowered = label.lower()
    if "pressure" in lowered or "induction" in lowered:
        y = -100.0
    elif "projection" in lowered or "constraint" in lowered:
        y = 90.0
    elif node_type == "correction_head":
        y = 110.0
    return {"x": float(index * 220), "y": y}


def _tensor_channels(shape: list[Any]) -> int | None:
    if not shape:
        return None
    for item in shape:
        text = str(item)
        if text.isdigit():
            return int(text)
    return None


def _activation_lookup(dataset_id: str | None, model_id: str) -> dict[str, dict[str, Any]]:
    if model_id == "classical_baseline":
        if dataset_id is None:
            return {}
        root = STATE_ROOT / "classical_baseline" / dataset_id / "activations" / "index.json"
    else:
        root = STATE_ROOT / model_id / "activations" / "index.json"
    if not root.exists():
        return {}
    layers = _read_json(root).get("layers", [])
    return {str(layer.get("id")): layer for layer in layers if isinstance(layer, dict)}


def _match_layer(label: str, node_id: str, lookup: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    keys = [node_id, _slug(label), label.replace(" ", "_").lower()]
    for key in keys:
        if key in lookup:
            return lookup[key]
    for key, value in lookup.items():
        if key in node_id or node_id in key:
            return value
    return None


def _blocks_for_payload(payload: dict[str, Any], dataset_id: str | None) -> list[dict[str, Any]]:
    if dataset_id and isinstance(payload.get("variants"), list):
        for variant in payload["variants"]:
            if isinstance(variant, dict) and variant.get("dataset") == dataset_id:
                return list(variant.get("blocks", []))
    return list(payload.get("blocks", []))


def _block_lookup(blocks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(block.get("id")): block for block in blocks if isinstance(block, dict) and block.get("id")}


def _detail_node(
    node_id: str,
    label: str,
    node_type: str,
    role: str,
    x: float,
    y: float,
    *,
    tensor_shape: list[Any] | None = None,
    params: int = 0,
    channels: int | None = None,
    repeats: int | None = None,
    activation_layer: str | None = None,
    activation: dict[str, Any] | None = None,
    dataset_fields: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "type": node_type,
        "label": label,
        "tensor_shape": tensor_shape or [],
        "params": params,
        "role": role,
        "position": {"x": x, "y": y},
        "metadata": {
            "dataset_fields": dataset_fields or [],
            "physical_meaning": role,
            "topology_role": "constraint_coupling" if node_type in {"constraint", "projection"} else "operator_stage",
            "channels": channels,
            "repeats": repeats,
            "activation_layer": activation_layer,
            "activation_mean": activation.get("mean") if activation else None,
            "activation_std": activation.get("std") if activation else None,
            "activation_max_abs": activation.get("max_abs") if activation else None,
            "preview_path": activation.get("preview_path") if activation else None,
        },
    }


def _with_defaults(block: dict[str, Any] | None, **defaults: Any) -> dict[str, Any]:
    merged = dict(defaults)
    if isinstance(block, dict):
        merged.update({key: value for key, value in block.items() if value is not None})
    return merged


def _detailed_hybrid_graph(
    payload: dict[str, Any],
    dataset_id: str | None,
    blocks: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    block_map = _block_lookup(blocks)
    dataset_fields = list(payload.get("input_fields", []))
    total_params = int(payload.get("parameter_count") or 0)

    if payload.get("model_id") == "turbulence_hybrid":
        flow_stem = _with_defaults(block_map.get("flow_stem"), tensor_shape=["5", "9", "3", "3", "3"])
        flow_stack = _with_defaults(block_map.get("flow_backbone"), depth=int(block_map.get("flow_backbone", {}).get("depth") or 5))
        flow_proj = _with_defaults(block_map.get("flow_projection"), tensor_shape=["5", "5", "3", "3", "3"])
        latent = _with_defaults(block_map.get("transport_latent"), tensor_shape=["5", "D", "H", "W"])
        pressure_fusion = _with_defaults(block_map.get("pressure_fusion"), tensor_shape=["14", "D", "H", "W"])
        pressure_stem = _with_defaults(block_map.get("pressure_stem"), tensor_shape=["1", "14", "3", "3", "3"])
        pressure_stack = _with_defaults(block_map.get("pressure_head"), depth=int(block_map.get("pressure_head", {}).get("depth") or 3))
        pressure_proj = _with_defaults(block_map.get("pressure_projection"), tensor_shape=["1", "1", "3", "3", "3"])
        output_block = _with_defaults(block_map.get("hybrid_output"), tensor_shape=["6", "D", "H", "W"])
        nodes = [
            _detail_node("input_fields", "Input field stack", "field_branch", "density, pressure, temperature, and velocity channels", 0, 0, tensor_shape=block_map.get("input_fields", {}).get("tensor_shape", ["6", "D", "H", "W"]), channels=6, dataset_fields=dataset_fields),
            _detail_node("conditioning_constants", "Conditioning constants", "field_branch", "broadcast constants merged into the operator volume", 0, 150, tensor_shape=block_map.get("conditioning_constants", {}).get("tensor_shape", ["3", "D", "H", "W"]), channels=3, dataset_fields=dataset_fields),
            _detail_node("flow_stem", "Encoder / stem", "conv", "lift primitive fields into the transport hidden volume", 200, 0, tensor_shape=flow_stem.get("tensor_shape", []), channels=_tensor_channels(flow_stem.get("tensor_shape", [])), params=max(total_params // 14, 1), activation_layer="flow_stem", activation=lookup.get("flow_stem"), dataset_fields=dataset_fields),
            _detail_node("flow_backbone", "Residual transport stack", "residual", "repeated conv-residual transport correction blocks", 400, 0, tensor_shape=flow_stack.get("tensor_shape", flow_stem.get("tensor_shape", [])), channels=_tensor_channels(flow_stem.get("tensor_shape", [])), repeats=int(flow_stack.get("depth") or 0), params=max(total_params // 4, 1), activation_layer="flow_latent", activation=lookup.get("flow_latent"), dataset_fields=dataset_fields),
            _detail_node("flow_projection", "Transport projection", "projection", "project hidden transport state into density, temperature, and velocity deltas", 600, 0, tensor_shape=flow_proj.get("tensor_shape", []), channels=_tensor_channels(flow_proj.get("tensor_shape", [])) or 5, params=max(total_params // 18, 1), dataset_fields=dataset_fields),
            _detail_node("transport_latent", "Latent transport field", "latent", "five-channel latent bundle for density, temperature, and velocity updates", 790, 0, tensor_shape=latent.get("tensor_shape", ["5", "D", "H", "W"]), channels=5, activation_layer="flow_latent", activation=lookup.get("flow_latent"), dataset_fields=dataset_fields),
            _detail_node("pressure_fusion", "Pressure fusion", "field_branch", "concatenate original state, transport latent, and constants before pressure correction", 790, 150, tensor_shape=pressure_fusion.get("tensor_shape", ["14", "D", "H", "W"]), channels=14, dataset_fields=dataset_fields),
            _detail_node("pressure_stem", "Pressure head stem", "conv", "lift fused state into the pressure-correction latent volume", 990, 150, tensor_shape=pressure_stem.get("tensor_shape", []), channels=_tensor_channels(pressure_stem.get("tensor_shape", [])), params=max(total_params // 16, 1), dataset_fields=dataset_fields),
            _detail_node("pressure_head", "Pressure correction stack", "correction_head", "branch-specific residual correction for log-pressure", 1190, 150, tensor_shape=pressure_stack.get("tensor_shape", pressure_stem.get("tensor_shape", [])), channels=_tensor_channels(pressure_stem.get("tensor_shape", [])), repeats=int(pressure_stack.get("depth") or 0), params=max(total_params // 5, 1), activation_layer="pressure_latent", activation=lookup.get("pressure_latent"), dataset_fields=dataset_fields),
            _detail_node("pressure_projection", "Pressure delta", "projection", "emit constrained pressure update", 1390, 150, tensor_shape=pressure_proj.get("tensor_shape", []), channels=_tensor_channels(pressure_proj.get("tensor_shape", [])) or 1, activation_layer="pressure_delta", activation=lookup.get("pressure_delta"), params=max(total_params // 20, 1), dataset_fields=dataset_fields),
            _detail_node("physics_link", "EOS coupling", "constraint", "thermodynamic constraint path couples pressure correction back to physical state", 1390, 280, tensor_shape=["1"], params=1, dataset_fields=dataset_fields),
            _detail_node("hybrid_output", "Decoder / output projection", "decoder", "recompose corrected primitive forecast", 1595, 50, tensor_shape=output_block.get("tensor_shape", ["6", "D", "H", "W"]), channels=6, params=max(total_params // 10, 1), dataset_fields=dataset_fields),
            _detail_node("rollout_loop", "Rollout loop", "rollout", "feed corrected output into the next recurrent forecast step", 1785, 50, tensor_shape=["6", "D", "H", "W"], channels=6, dataset_fields=dataset_fields),
        ]
        edges = [
            {"source": "input_fields", "target": "flow_stem", "edge_type": "tensor_flow", "tensor_shape": flow_stem.get("tensor_shape", [])},
            {"source": "conditioning_constants", "target": "flow_stem", "edge_type": "tensor_flow", "tensor_shape": flow_stem.get("tensor_shape", [])},
            {"source": "flow_stem", "target": "flow_backbone", "edge_type": "tensor_flow", "tensor_shape": flow_stem.get("tensor_shape", [])},
            {"source": "flow_backbone", "target": "flow_projection", "edge_type": "tensor_flow", "tensor_shape": flow_proj.get("tensor_shape", [])},
            {"source": "flow_projection", "target": "transport_latent", "edge_type": "tensor_flow", "tensor_shape": latent.get("tensor_shape", [])},
            {"source": "input_fields", "target": "pressure_fusion", "edge_type": "skip_connection", "tensor_shape": pressure_fusion.get("tensor_shape", [])},
            {"source": "conditioning_constants", "target": "pressure_fusion", "edge_type": "skip_connection", "tensor_shape": pressure_fusion.get("tensor_shape", [])},
            {"source": "transport_latent", "target": "pressure_fusion", "edge_type": "tensor_flow", "tensor_shape": pressure_fusion.get("tensor_shape", [])},
            {"source": "pressure_fusion", "target": "pressure_stem", "edge_type": "tensor_flow", "tensor_shape": pressure_stem.get("tensor_shape", [])},
            {"source": "pressure_stem", "target": "pressure_head", "edge_type": "tensor_flow", "tensor_shape": pressure_stem.get("tensor_shape", [])},
            {"source": "pressure_head", "target": "pressure_projection", "edge_type": "correction", "tensor_shape": pressure_proj.get("tensor_shape", [])},
            {"source": "pressure_projection", "target": "hybrid_output", "edge_type": "correction", "tensor_shape": output_block.get("tensor_shape", [])},
            {"source": "physics_link", "target": "hybrid_output", "edge_type": "physics_constraint", "tensor_shape": output_block.get("tensor_shape", [])},
            {"source": "transport_latent", "target": "hybrid_output", "edge_type": "residual", "tensor_shape": output_block.get("tensor_shape", [])},
            {"source": "hybrid_output", "target": "rollout_loop", "edge_type": "rollout", "tensor_shape": ["6", "D", "H", "W"]},
            {"source": "rollout_loop", "target": "input_fields", "edge_type": "rollout", "tensor_shape": ["6", "D", "H", "W"]},
        ]
        return nodes, edges

    if payload.get("model_id") == "mhd_hybrid":
        transport_stem = _with_defaults(block_map.get("transport_stem"), tensor_shape=["7", "9", "3", "3", "3"])
        transport_stack = _with_defaults(block_map.get("transport_backbone"), depth=int(block_map.get("transport_backbone", {}).get("depth") or 5))
        transport_proj = _with_defaults(block_map.get("transport_projection"), tensor_shape=["4", "7", "3", "3", "3"])
        transport_state = _with_defaults(block_map.get("transport_state"), tensor_shape=["7", "D", "H", "W"])
        induction_fusion = _with_defaults(block_map.get("induction_fusion"), tensor_shape=["16", "D", "H", "W"])
        induction_stem = _with_defaults(block_map.get("induction_stem"), tensor_shape=["3", "16", "3", "3", "3"])
        induction_stack = _with_defaults(block_map.get("induction_head"), depth=int(block_map.get("induction_head", {}).get("depth") or 4))
        induction_proj = _with_defaults(block_map.get("induction_projection"), tensor_shape=["3", "3", "3", "3", "3"])
        divergence_proj = _with_defaults(block_map.get("divergence_projection"), tensor_shape=["3", "D", "H", "W"])
        joint_fusion = _with_defaults(block_map.get("joint_fusion"), tensor_shape=["9", "D", "H", "W"])
        joint_stem = _with_defaults(block_map.get("joint_stem"), tensor_shape=["7", "9", "3", "3", "3"])
        joint_stack = _with_defaults(block_map.get("joint_corrector"), depth=int(block_map.get("joint_corrector", {}).get("depth") or 2))
        joint_proj = _with_defaults(block_map.get("joint_projection"), tensor_shape=["7", "7", "3", "3", "3"])
        output_block = _with_defaults(block_map.get("hybrid_output"), tensor_shape=["7", "D", "H", "W"])
        nodes = [
            _detail_node("input_fields", "Primitive MHD field stack", "field_branch", "density, magnetic field, and velocity channels", 0, 10, tensor_shape=block_map.get("input_fields", {}).get("tensor_shape", ["7", "D", "H", "W"]), channels=7, dataset_fields=dataset_fields),
            _detail_node("conditioning_constants", "Conditioning constants", "field_branch", "broadcast plasma/control scalars", 0, 170, tensor_shape=block_map.get("conditioning_constants", {}).get("tensor_shape", ["2", "D", "H", "W"]), channels=2, dataset_fields=dataset_fields),
            _detail_node("transport_stem", "Transport stem", "conv", "lift primitive state into transport hidden channels", 190, 10, tensor_shape=transport_stem.get("tensor_shape", []), channels=_tensor_channels(transport_stem.get("tensor_shape", [])), params=max(total_params // 18, 1), dataset_fields=dataset_fields),
            _detail_node("transport_backbone", "Transport residual stack", "residual", "advance density and momentum through repeated conv-residual blocks", 385, 10, tensor_shape=transport_stack.get("tensor_shape", transport_stem.get("tensor_shape", [])), channels=_tensor_channels(transport_stem.get("tensor_shape", [])), repeats=int(transport_stack.get("depth") or 0), params=max(total_params // 5, 1), activation_layer="transport_state", activation=lookup.get("transport_state"), dataset_fields=dataset_fields),
            _detail_node("transport_projection", "Transport projection", "projection", "emit density and momentum deltas", 580, 10, tensor_shape=transport_proj.get("tensor_shape", []), channels=_tensor_channels(transport_proj.get("tensor_shape", [])), params=max(total_params // 18, 1), dataset_fields=dataset_fields),
            _detail_node("transport_state", "Transported state", "latent", "updated rho and velocity with magnetic carry-through", 775, 10, tensor_shape=transport_state.get("tensor_shape", ["7", "D", "H", "W"]), channels=7, activation_layer="transport_state", activation=lookup.get("transport_state"), dataset_fields=dataset_fields),
            _detail_node("induction_fusion", "Induction fusion", "field_branch", "original state + transported state + constants", 775, 170, tensor_shape=induction_fusion.get("tensor_shape", ["16", "D", "H", "W"]), channels=16, dataset_fields=dataset_fields),
            _detail_node("induction_stem", "Induction stem", "conv", "lift magnetic update branch into induction latent", 975, 170, tensor_shape=induction_stem.get("tensor_shape", []), channels=_tensor_channels(induction_stem.get("tensor_shape", [])), params=max(total_params // 18, 1), dataset_fields=dataset_fields),
            _detail_node("induction_head", "Induction branch stack", "correction_head", "dedicated magnetic update branch", 1170, 170, tensor_shape=induction_stack.get("tensor_shape", induction_stem.get("tensor_shape", [])), channels=_tensor_channels(induction_stem.get("tensor_shape", [])), repeats=int(induction_stack.get("depth") or 0), params=max(total_params // 6, 1), dataset_fields=dataset_fields),
            _detail_node("induction_projection", "Magnetic delta", "projection", "emit B-field correction", 1365, 170, tensor_shape=induction_proj.get("tensor_shape", []), channels=_tensor_channels(induction_proj.get("tensor_shape", [])) or 3, dataset_fields=dataset_fields),
            _detail_node("divergence_projection", "Divergence-free projection", "constraint", "project magnetic field back toward the div-free manifold", 1365, 315, tensor_shape=divergence_proj.get("tensor_shape", ["3", "D", "H", "W"]), channels=3, activation_layer="projected_bx", activation=lookup.get("projected_bx"), dataset_fields=dataset_fields),
            _detail_node("joint_fusion", "Joint correction fusion", "field_branch", "projected state plus constants routed into cleanup branch", 1560, 80, tensor_shape=joint_fusion.get("tensor_shape", ["9", "D", "H", "W"]), channels=9, dataset_fields=dataset_fields),
            _detail_node("joint_stem", "Joint corrector stem", "conv", "lift recomposed state into cleanup latent", 1745, 80, tensor_shape=joint_stem.get("tensor_shape", []), channels=_tensor_channels(joint_stem.get("tensor_shape", [])), params=max(total_params // 18, 1), dataset_fields=dataset_fields),
            _detail_node("joint_corrector", "Joint corrector stack", "residual", "residual cleanup across the recomposed primitive state", 1940, 80, tensor_shape=joint_stack.get("tensor_shape", joint_stem.get("tensor_shape", [])), channels=_tensor_channels(joint_stem.get("tensor_shape", [])), repeats=int(joint_stack.get("depth") or 0), params=max(total_params // 4, 1), activation_layer="joint_correction", activation=lookup.get("joint_correction"), dataset_fields=dataset_fields),
            _detail_node("joint_projection", "Joint cleanup projection", "projection", "emit residual cleanup field", 2135, 80, tensor_shape=joint_proj.get("tensor_shape", []), channels=_tensor_channels(joint_proj.get("tensor_shape", [])) or 7, dataset_fields=dataset_fields),
            _detail_node("hybrid_output", "Decoder / output projection", "decoder", "final rho, magnetic, and velocity forecast", 2325, 80, tensor_shape=output_block.get("tensor_shape", ["7", "D", "H", "W"]), channels=7, activation_layer="corrected_state", activation=lookup.get("corrected_state"), params=max(total_params // 12, 1), dataset_fields=dataset_fields),
            _detail_node("rollout_loop", "Rollout loop", "rollout", "feed corrected MHD state into the next forecast step", 2510, 80, tensor_shape=["7", "D", "H", "W"], channels=7, dataset_fields=dataset_fields),
        ]
        edges = [
            {"source": "input_fields", "target": "transport_stem", "edge_type": "tensor_flow", "tensor_shape": transport_stem.get("tensor_shape", [])},
            {"source": "conditioning_constants", "target": "transport_stem", "edge_type": "tensor_flow", "tensor_shape": transport_stem.get("tensor_shape", [])},
            {"source": "transport_stem", "target": "transport_backbone", "edge_type": "tensor_flow", "tensor_shape": transport_stem.get("tensor_shape", [])},
            {"source": "transport_backbone", "target": "transport_projection", "edge_type": "tensor_flow", "tensor_shape": transport_proj.get("tensor_shape", [])},
            {"source": "transport_projection", "target": "transport_state", "edge_type": "tensor_flow", "tensor_shape": transport_state.get("tensor_shape", [])},
            {"source": "input_fields", "target": "induction_fusion", "edge_type": "skip_connection", "tensor_shape": induction_fusion.get("tensor_shape", [])},
            {"source": "conditioning_constants", "target": "induction_fusion", "edge_type": "skip_connection", "tensor_shape": induction_fusion.get("tensor_shape", [])},
            {"source": "transport_state", "target": "induction_fusion", "edge_type": "tensor_flow", "tensor_shape": induction_fusion.get("tensor_shape", [])},
            {"source": "induction_fusion", "target": "induction_stem", "edge_type": "tensor_flow", "tensor_shape": induction_stem.get("tensor_shape", [])},
            {"source": "induction_stem", "target": "induction_head", "edge_type": "tensor_flow", "tensor_shape": induction_stem.get("tensor_shape", [])},
            {"source": "induction_head", "target": "induction_projection", "edge_type": "correction", "tensor_shape": induction_proj.get("tensor_shape", [])},
            {"source": "induction_projection", "target": "divergence_projection", "edge_type": "physics_constraint", "tensor_shape": divergence_proj.get("tensor_shape", [])},
            {"source": "divergence_projection", "target": "joint_fusion", "edge_type": "physics_constraint", "tensor_shape": joint_fusion.get("tensor_shape", [])},
            {"source": "conditioning_constants", "target": "joint_fusion", "edge_type": "skip_connection", "tensor_shape": joint_fusion.get("tensor_shape", [])},
            {"source": "joint_fusion", "target": "joint_stem", "edge_type": "tensor_flow", "tensor_shape": joint_stem.get("tensor_shape", [])},
            {"source": "joint_stem", "target": "joint_corrector", "edge_type": "tensor_flow", "tensor_shape": joint_stem.get("tensor_shape", [])},
            {"source": "joint_corrector", "target": "joint_projection", "edge_type": "correction", "tensor_shape": joint_proj.get("tensor_shape", [])},
            {"source": "joint_projection", "target": "hybrid_output", "edge_type": "residual", "tensor_shape": output_block.get("tensor_shape", [])},
            {"source": "transport_state", "target": "hybrid_output", "edge_type": "skip_connection", "tensor_shape": output_block.get("tensor_shape", [])},
            {"source": "hybrid_output", "target": "rollout_loop", "edge_type": "rollout", "tensor_shape": ["7", "D", "H", "W"]},
            {"source": "rollout_loop", "target": "input_fields", "edge_type": "rollout", "tensor_shape": ["7", "D", "H", "W"]},
        ]
        return nodes, edges

    return None


def _build_nodes(payload: dict[str, Any], dataset_id: str | None) -> list[dict[str, Any]]:
    lookup = _activation_lookup(dataset_id, str(payload["model_id"]))
    blocks = _blocks_for_payload(payload, dataset_id)
    detailed = _detailed_hybrid_graph(payload, dataset_id, blocks, lookup)
    if detailed:
        return detailed[0]
    if not blocks:
        flow = payload.get("operator_flow", [])
        blocks = [{"id": _slug(str(item.get("stage", f"stage_{index}"))), "label": item.get("stage"), "role": item.get("role")} for index, item in enumerate(flow)]
    nodes: list[dict[str, Any]] = []
    total_params = int(payload.get("parameter_count") or 0)
    per_node = int(total_params / max(len(blocks), 1)) if total_params else 0
    for index, block in enumerate(blocks):
        label = str(block.get("label") or block.get("stage") or block.get("id") or f"Stage {index + 1}")
        role = str(block.get("role") or "")
        node_id = str(block.get("id") or _slug(label))
        matched = _match_layer(label, node_id, lookup)
        node_type = _infer_type(label, role)
        shape = list(block.get("tensor_shape", [])) if isinstance(block.get("tensor_shape"), list) else []
        if not shape and matched and isinstance(matched.get("shape"), list):
            shape = list(matched["shape"])
        nodes.append(
            {
                "id": node_id,
                "type": node_type,
                "label": label,
                "tensor_shape": shape,
                "params": int(block.get("params") or per_node),
                "role": role,
                "position": _positions(len(blocks), label, node_type, index),
                "metadata": {
                    "dataset_fields": payload.get("input_fields", []),
                    "physical_meaning": role,
                    "topology_role": "constraint_coupling" if node_type in {"constraint", "projection"} else "operator_stage",
                    "activation_mean": matched.get("mean") if matched else None,
                    "activation_std": matched.get("std") if matched else None,
                    "activation_max_abs": matched.get("max_abs") if matched else None,
                },
            }
        )
    return nodes


def _build_edges(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    for left, right in zip(nodes, nodes[1:]):
        edges.append(
            {
                "source": left["id"],
                "target": right["id"],
                "edge_type": "tensor_flow",
                "tensor_shape": right.get("tensor_shape", []),
            }
        )
    if len(nodes) > 3:
        edges.append(
            {
                "source": nodes[0]["id"],
                "target": nodes[-1]["id"],
                "edge_type": "skip_connection",
                "tensor_shape": nodes[-1].get("tensor_shape", []),
            }
        )
    for node in nodes:
        if node["type"] in {"constraint", "projection"}:
            edges.append(
                {
                    "source": node["id"],
                    "target": nodes[-1]["id"],
                    "edge_type": "physics_constraint",
                    "tensor_shape": nodes[-1].get("tensor_shape", []),
                }
            )
        if node["type"] == "correction_head":
            edges.append(
                {
                    "source": node["id"],
                    "target": nodes[-1]["id"],
                    "edge_type": "correction",
                    "tensor_shape": nodes[-1].get("tensor_shape", []),
                }
            )
    return edges


def _build_edges_for_payload(payload: dict[str, Any], dataset_id: str | None, nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = _activation_lookup(dataset_id, str(payload["model_id"]))
    blocks = _blocks_for_payload(payload, dataset_id)
    detailed = _detailed_hybrid_graph(payload, dataset_id, blocks, lookup)
    if detailed:
        return detailed[1]
    return _build_edges(nodes)


def _export_payload(payload: dict[str, Any], dataset_id: str | None) -> dict[str, Any]:
    nodes = _build_nodes(payload, dataset_id)
    graph = {
        "available": True,
        "model_id": payload["model_id"],
        "dataset_id": dataset_id,
        "title": payload.get("title"),
        "nodes": nodes,
        "edges": _build_edges_for_payload(payload, dataset_id, nodes),
        "notes": payload.get("notes", []),
    }
    out_path = _graph_path(str(payload["model_id"]), dataset_id)
    _write_json(out_path, graph)
    return {
        "model_id": payload["model_id"],
        "dataset_id": dataset_id,
        "path": str(out_path.relative_to(REPO_ROOT)),
    }


def main() -> None:
    exports: list[dict[str, Any]] = []
    for path in sorted(ARCHITECTURE_ROOT.glob("*.json")):
        payload = _read_json(path)
        if isinstance(payload.get("variants"), list):
            for variant in payload["variants"]:
                if not isinstance(variant, dict):
                    continue
                combined = {**payload, **variant}
                dataset_id = combined.get("dataset")
                exports.append(_export_payload(combined, str(dataset_id) if dataset_id else None))
        else:
            exports.append(_export_payload(payload, str(payload.get("dataset")) if payload.get("dataset") else None))
    _write_json(OUT_ROOT / "index.json", {"available": True, "graphs": exports})


if __name__ == "__main__":
    main()
