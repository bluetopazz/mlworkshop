from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from physics_ai.archive_loader import load_torch_archive

try:
    import torch
    import torch.fx
    from torch.fx.passes.shape_prop import ShapeProp
except Exception:  # pragma: no cover
    torch = None

from physics_ai.inference_models import (
    CompositeHybridMHDPINN3D,
    CompositeHybridPINN3D,
)
import physics_ai.inference_models as inference_models


REPO_ROOT = Path(__file__).resolve().parents[1]
HYBRID_ROOT = REPO_ROOT.parent / "HybridNets"
OUT_ROOT = REPO_ROOT / "artifacts" / "physics_ai" / "model_architecture_truth"
ARCH_ROOT = REPO_ROOT / "artifacts" / "physics_ai" / "model_architectures"

def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(item) for item in value]
    if torch is not None and isinstance(value, torch.Size):
        return [int(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(payload), indent=2), encoding="utf-8")


def _relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def _load_state_dict(checkpoint_path: Path) -> dict[str, Any]:
    payload = load_torch_archive(checkpoint_path, as_torch=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    return dict(payload)


def _load_sample(sample_path: Path) -> dict[str, Any]:
    payload = load_torch_archive(sample_path, as_torch=True)
    return dict(payload)


def _to_device_tree(value: Any, device: "torch.device") -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _to_device_tree(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device_tree(item, device) for item in value)
    return value


def _first_tensor(value: Any) -> "torch.Tensor | None":
    if torch is not None and isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def _shape_of(value: Any) -> list[int] | list[list[int]]:
    if torch is not None and isinstance(value, torch.Tensor):
        return [int(item) for item in value.shape]
    if isinstance(value, dict):
        shapes = [_shape_of(item) for item in value.values()]
        return [shape for shape in shapes if shape]
    if isinstance(value, (list, tuple)):
        shapes = [_shape_of(item) for item in value]
        return [shape for shape in shapes if shape]
    return []


def _module_kind(module: Any, target: Any) -> str:
    name = module.__class__.__name__ if module is not None else str(target)
    lowered = name.lower()
    target_text = str(target).lower()
    if "conv3d" in lowered:
        return "conv"
    if "batchnorm" in lowered or "norm" in lowered:
        return "normalization"
    if "residual" in lowered or ".blocks." in target_text or "backbone" in target_text:
        return "residual"
    if "pressure" in lowered or "induction" in lowered or "corrector" in lowered or "head" in lowered:
        return "correction_head"
    return "operator"


def _function_kind(target: Any) -> str:
    text = getattr(target, "__name__", str(target)).lower()
    if "cat" in text or "stack" in text:
        return "merge"
    if "projection" in text or "safe_log_positive" in text:
        return "constraint"
    if "getitem" in text or "slice" in text:
        return "routing"
    if "add" in text:
        return "residual"
    if "tanh" in text or "exp" in text or "log" in text or "gelu" in text or "clamp" in text:
        return "activation"
    return "function"


def _physics_role(name: str, kind: str) -> str:
    lowered = name.lower()
    if "pressure" in lowered:
        return "pressure / eos coupling"
    if "induction" in lowered or "magnetic" in lowered:
        return "magnetic update"
    if "projection" in lowered or "divergence" in lowered:
        return "physics constraint"
    if "corrector" in lowered or "correction" in lowered:
        return "residual correction"
    if "transport" in lowered or "flow" in lowered:
        return "transport operator"
    if kind == "input":
        return "field input"
    return "operator stage"


def _tensor_meta_shape(node: Any) -> list[int] | list[list[int]]:
    meta = node.meta.get("tensor_meta")
    if meta is not None and hasattr(meta, "shape"):
        return [int(item) for item in meta.shape]
    val = node.meta.get("val")
    if torch is not None and isinstance(val, torch.Tensor):
        return [int(item) for item in val.shape]
    if isinstance(val, (tuple, list)):
        shapes: list[list[int]] = []
        for item in val:
            if torch is not None and isinstance(item, torch.Tensor):
                shapes.append([int(dim) for dim in item.shape])
        return shapes
    if isinstance(val, dict):
        shapes = []
        for item in val.values():
            if torch is not None and isinstance(item, torch.Tensor):
                shapes.append([int(dim) for dim in item.shape])
        return shapes
    return []


def _group_info(layer_name: str) -> tuple[str | None, str | None]:
    match = re.search(r"(.+?\.blocks)\.(\d+)(?:\.|$)", layer_name)
    if not match:
        return None, None
    group_id = match.group(1)
    return group_id, group_id.replace(".", " ")


def _hookable_modules(model: "torch.nn.Module") -> dict[str, "torch.nn.Module"]:
    modules: dict[str, torch.nn.Module] = {}
    for name, module in model.named_modules():
        if not name:
            continue
        if len(list(module.children())) == 0 or "blocks." in name or name.count(".") <= 1:
            modules[name] = module
    return modules


def _capture_module_shapes(model: "torch.nn.Module", args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    captured: dict[str, dict[str, Any]] = {}
    hooks = []

    def register(name: str, module: "torch.nn.Module") -> None:
        def hook(_module: "torch.nn.Module", inputs: tuple[Any, ...], output: Any) -> None:
            captured[name] = {
                "layer_name": name,
                "layer_type": _module.__class__.__name__,
                "input_shape": _shape_of(inputs[0] if inputs else []),
                "output_shape": _shape_of(output),
                "params": int(sum(parameter.numel() for parameter in _module.parameters())),
                "kernel_size": list(getattr(_module, "kernel_size", [])) if hasattr(_module, "kernel_size") else [],
                "stride": list(getattr(_module, "stride", [])) if hasattr(_module, "stride") else [],
                "activation": "gelu" if "gelu" in name.lower() else "",
            }

        hooks.append(module.register_forward_hook(hook))

    for name, module in _hookable_modules(model).items():
        register(name, module)
    with torch.no_grad():
        model(*args, **kwargs)
    for hook in hooks:
        hook.remove()
    return captured


def _trace_model_graph(model: "torch.nn.Module", args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any | None, str | None]:
    try:
        tracer = torch.fx.Tracer(
            autowrap_functions=(
                inference_models.safe_log_positive,
                inference_models.build_conservative_transport_state,
                inference_models.primitive_to_momentum,
                inference_models.momentum_to_velocity,
                inference_models.pack_primitive_state,
                inference_models.spectral_divergence_free_projection,
                inference_models.unpack_primitive_state,
            ),
        )
        traced_graph = tracer.trace(model, concrete_args={"apply_corrector": kwargs["apply_corrector"]} if "apply_corrector" in kwargs else None)
        graph_module = torch.fx.GraphModule(model, traced_graph)
        ShapeProp(graph_module).propagate(*args)
        return graph_module, None
    except Exception as exc:
        return None, f"{exc.__class__.__name__}: {exc}"


def _edge_type(source_kind: str, target_kind: str) -> str:
    if target_kind == "constraint":
        return "physics_constraint"
    if target_kind == "correction_head":
        return "correction"
    if source_kind == "residual" or target_kind == "residual":
        return "residual"
    return "tensor_flow"


def _build_truth_payload(
    *,
    model_id: str,
    dataset_id: str,
    title: str,
    model: "torch.nn.Module",
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    input_fields: list[str],
    output_fields: list[str],
) -> dict[str, Any]:
    module_shapes = _capture_module_shapes(model, args, kwargs)
    graph_module, fx_error = _trace_model_graph(model, args, kwargs)
    modules = dict(model.named_modules())
    layers: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    node_depth: dict[str, int] = {}

    if graph_module is not None:
        for depth, node in enumerate(graph_module.graph.nodes):
            node_id = node.name
            if node.op == "placeholder":
                kind = "input"
                label = str(node.target)
                layer = {
                    "id": node_id,
                    "layer_name": label,
                    "module_path": None,
                    "layer_type": "input",
                    "kind": kind,
                    "input_shape": [],
                    "output_shape": _tensor_meta_shape(node),
                    "params": 0,
                    "kernel_size": [],
                    "stride": [],
                    "activation": "",
                    "stage_depth": depth,
                    "physics_role": _physics_role(label, kind),
                    "parents": [],
                    "children": [],
                }
            elif node.op == "call_module":
                module_path = str(node.target)
                module = modules.get(module_path)
                stats = module_shapes.get(module_path, {})
                label = module_path.split(".")[-1]
                kind = _module_kind(module, module_path)
                layer = {
                    "id": node_id,
                    "layer_name": label,
                    "module_path": module_path,
                    "layer_type": module.__class__.__name__ if module is not None else "module",
                    "kind": kind,
                    "input_shape": stats.get("input_shape", _tensor_meta_shape(node)),
                    "output_shape": stats.get("output_shape", _tensor_meta_shape(node)),
                    "params": int(stats.get("params", sum(parameter.numel() for parameter in module.parameters()) if module is not None else 0)),
                    "kernel_size": stats.get("kernel_size", list(getattr(module, "kernel_size", [])) if module is not None and hasattr(module, "kernel_size") else []),
                    "stride": stats.get("stride", list(getattr(module, "stride", [])) if module is not None and hasattr(module, "stride") else []),
                    "activation": stats.get("activation", ""),
                    "stage_depth": depth,
                    "physics_role": _physics_role(module_path, kind),
                    "parents": [],
                    "children": [],
                }
            elif node.op == "call_function":
                label = getattr(node.target, "__name__", str(node.target))
                kind = _function_kind(node.target)
                layer = {
                    "id": node_id,
                    "layer_name": label,
                    "module_path": None,
                    "layer_type": "function",
                    "kind": kind,
                    "input_shape": [],
                    "output_shape": _tensor_meta_shape(node),
                    "params": 0,
                    "kernel_size": [],
                    "stride": [],
                    "activation": label if kind == "activation" else "",
                    "stage_depth": depth,
                    "physics_role": _physics_role(label, kind),
                    "parents": [],
                    "children": [],
                }
            elif node.op == "call_method":
                label = str(node.target)
                kind = _function_kind(node.target)
                layer = {
                    "id": node_id,
                    "layer_name": label,
                    "module_path": None,
                    "layer_type": "method",
                    "kind": kind,
                    "input_shape": [],
                    "output_shape": _tensor_meta_shape(node),
                    "params": 0,
                    "kernel_size": [],
                    "stride": [],
                    "activation": label if kind == "activation" else "",
                    "stage_depth": depth,
                    "physics_role": _physics_role(label, kind),
                    "parents": [],
                    "children": [],
                }
            else:
                layer = {
                    "id": node_id,
                    "layer_name": str(node.target),
                    "module_path": None,
                    "layer_type": node.op,
                    "kind": "output" if node.op == "output" else "operator",
                    "input_shape": [],
                    "output_shape": _tensor_meta_shape(node),
                    "params": 0,
                    "kernel_size": [],
                    "stride": [],
                    "activation": "",
                    "stage_depth": depth,
                    "physics_role": _physics_role(str(node.target), node.op),
                    "parents": [],
                    "children": [],
                }
            group_id, group_label = _group_info(str(layer.get("module_path") or ""))
            if group_id and group_label:
                layer["group_id"] = group_id
                if group_id not in groups:
                    groups[group_id] = {"id": group_id, "label": group_label, "members": [], "type": "residual_group"}
                groups[group_id]["members"].append(node_id)
            node_depth[node_id] = depth
            layers.append(layer)

        layer_map = {layer["id"]: layer for layer in layers}
        for node in graph_module.graph.nodes:
            target_layer = layer_map.get(node.name)
            if target_layer is None:
                continue
            input_nodes = [arg for arg in node.all_input_nodes]
            for source in input_nodes:
                source_layer = layer_map.get(source.name)
                if source_layer is None:
                    continue
                target_layer["parents"].append(source.name)
                source_layer["children"].append(node.name)
                edges.append(
                    {
                        "source": source.name,
                        "target": node.name,
                        "edge_type": _edge_type(str(source_layer.get("kind")), str(target_layer.get("kind"))),
                    }
                )
    else:
        ordered = list(module_shapes.values())
        for depth, stats in enumerate(ordered):
            layer_id = stats["layer_name"].replace(".", "_")
            kind = _module_kind(modules.get(stats["layer_name"]), stats["layer_name"])
            layers.append(
                {
                    "id": layer_id,
                    "layer_name": stats["layer_name"].split(".")[-1],
                    "module_path": stats["layer_name"],
                    "layer_type": stats["layer_type"],
                    "kind": kind,
                    "input_shape": stats["input_shape"],
                    "output_shape": stats["output_shape"],
                    "params": stats["params"],
                    "kernel_size": stats["kernel_size"],
                    "stride": stats["stride"],
                    "activation": stats["activation"],
                    "stage_depth": depth,
                    "physics_role": _physics_role(stats["layer_name"], kind),
                    "parents": [] if depth == 0 else [ordered[depth - 1]["layer_name"].replace(".", "_")],
                    "children": [] if depth == len(ordered) - 1 else [ordered[min(depth + 1, len(ordered) - 1)]["layer_name"].replace(".", "_")],
                }
            )
            if depth > 0:
                edges.append({"source": ordered[depth - 1]["layer_name"].replace(".", "_"), "target": layer_id, "edge_type": "tensor_flow"})

    for group in groups.values():
        group["count"] = len(group["members"])
        group["expandable"] = True
        member_layers = [layer for layer in layers if layer["id"] in group["members"]]
        if member_layers:
            group["input_shape"] = member_layers[0]["input_shape"]
            group["output_shape"] = member_layers[-1]["output_shape"]
            group["params"] = int(sum(int(layer["params"]) for layer in member_layers))

    summary = {
        "input_fields": input_fields,
        "output_fields": output_fields,
        "total_layers": len(layers),
        "total_edges": len(edges),
        "total_params": int(sum(parameter.numel() for parameter in model.parameters())),
        "fx_available": graph_module is not None,
        "fx_error": fx_error,
    }
    return {
        "available": True,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "title": title,
        "summary": summary,
        "layers": layers,
        "edges": edges,
        "groups": list(groups.values()),
        "extraction_method": {
          "graph": "torch.fx" if graph_module is not None else "forward_hook_fallback",
          "shape_propagation": "torch.fx.ShapeProp" if graph_module is not None else "forward_hook",
        },
    }


def _write_truth_file(file_name: str, payload: dict[str, Any]) -> str:
    path = OUT_ROOT / file_name
    _write_json(path, payload)
    return _relative(path)


def _update_architecture_manifest(model_id: str, truth_path: str) -> None:
    path = ARCH_ROOT / f"{model_id}.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["architecture_truth_path"] = truth_path
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    if torch is None:
        raise RuntimeError("torch is required for architecture truth export")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [
        {
            "model_id": "turbulence_hybrid",
            "dataset_id": "turbulence_gravity_cooling",
            "title": "CompositeHybridPINN3D",
            "model": CompositeHybridPINN3D(),
            "checkpoint_path": HYBRID_ROOT / "notebooks" / "logs" / "best_composite_hybrid_pinn_tgc_model.pt",
            "sample_path": HYBRID_ROOT / "notebooks" / "cache" / "batches" / "sample0.pt",
            "input_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
            "output_fields": ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"],
        },
        {
            "model_id": "mhd_hybrid",
            "dataset_id": "MHD_64",
            "title": "CompositeHybridMHDPINN3D",
            "model": CompositeHybridMHDPINN3D(),
            "checkpoint_path": HYBRID_ROOT / "notebooks_mhd64" / "checkpoints" / "best_mhd_hybrid_model.pt",
            "sample_path": HYBRID_ROOT / "notebooks_mhd64" / "cache" / "batches" / "sample0.pt",
            "input_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
            "output_fields": ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"],
        },
    ]
    index: list[dict[str, Any]] = []
    for spec in specs:
        model = spec["model"].to(device)
        state_dict = _to_device_tree(_load_state_dict(spec["checkpoint_path"]), device)
        model.load_state_dict(state_dict)
        model.eval()
        sample = _to_device_tree(_load_sample(spec["sample_path"]), device)
        x = sample["x"].unsqueeze(0).to(device=device, dtype=torch.float32)
        constants = sample["constants"].unsqueeze(0).to(device=device, dtype=torch.float32)
        kwargs = {"apply_corrector": True} if spec["model_id"] == "mhd_hybrid" else {}
        payload = _build_truth_payload(
            model_id=spec["model_id"],
            dataset_id=spec["dataset_id"],
            title=spec["title"],
            model=model,
            args=(x, constants),
            kwargs=kwargs,
            input_fields=spec["input_fields"],
            output_fields=spec["output_fields"],
        )
        truth_path = _write_truth_file(f"{spec['model_id']}__{spec['dataset_id']}.json", payload)
        _update_architecture_manifest(spec["model_id"], truth_path)
        index.append({"model_id": spec["model_id"], "dataset_id": spec["dataset_id"], "path": truth_path})
    _write_json(OUT_ROOT / "index.json", {"available": True, "exports": index})


if __name__ == "__main__":
    main()
