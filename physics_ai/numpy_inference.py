from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


Array = np.ndarray
StateDict = Mapping[str, Array]


def gelu(x: Array) -> Array:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def conv3d(x: Array, weight: Array, bias: Array | None = None, padding: int = 1) -> Array:
    padded = np.pad(x, ((0, 0), (padding, padding), (padding, padding), (padding, padding)), mode="constant")
    out_channels = weight.shape[0]
    depth, height, width = x.shape[1:]
    out = np.zeros((out_channels, depth, height, width), dtype=np.float32)
    for out_idx in range(out_channels):
        acc = np.zeros((depth, height, width), dtype=np.float32)
        for in_idx in range(weight.shape[1]):
            kernel = weight[out_idx, in_idx]
            for kd in range(kernel.shape[0]):
                for kh in range(kernel.shape[1]):
                    for kw in range(kernel.shape[2]):
                        coeff = np.float32(kernel[kd, kh, kw])
                        if coeff == 0:
                            continue
                        acc += coeff * padded[in_idx, kd : kd + depth, kh : kh + height, kw : kw + width]
        if bias is not None:
            acc += np.float32(bias[out_idx])
        out[out_idx] = acc
    return out


def batch_norm_eval(x: Array, prefix: str, state_dict: StateDict, eps: float = 1e-5) -> Array:
    weight = np.asarray(state_dict[f"{prefix}.weight"], dtype=np.float32).reshape((-1, 1, 1, 1))
    bias = np.asarray(state_dict[f"{prefix}.bias"], dtype=np.float32).reshape((-1, 1, 1, 1))
    running_mean = np.asarray(state_dict[f"{prefix}.running_mean"], dtype=np.float32).reshape((-1, 1, 1, 1))
    running_var = np.asarray(state_dict[f"{prefix}.running_var"], dtype=np.float32).reshape((-1, 1, 1, 1))
    return ((x - running_mean) / np.sqrt(running_var + eps)) * weight + bias


def residual_block(x: Array, prefix: str, state_dict: StateDict) -> Array:
    h = conv3d(x, np.asarray(state_dict[f"{prefix}.conv1.weight"], dtype=np.float32), np.asarray(state_dict[f"{prefix}.conv1.bias"], dtype=np.float32))
    h = batch_norm_eval(h, f"{prefix}.norm1", state_dict)
    h = gelu(h)
    h = conv3d(h, np.asarray(state_dict[f"{prefix}.conv2.weight"], dtype=np.float32), np.asarray(state_dict[f"{prefix}.conv2.bias"], dtype=np.float32))
    h = batch_norm_eval(h, f"{prefix}.norm2", state_dict)
    return gelu(x + h)


def composite_residual_block(x: Array, prefix: str, state_dict: StateDict) -> Array:
    h = conv3d(x, np.asarray(state_dict[f"{prefix}.block.0.weight"], dtype=np.float32), np.asarray(state_dict[f"{prefix}.block.0.bias"], dtype=np.float32))
    h = batch_norm_eval(h, f"{prefix}.block.1", state_dict)
    h = gelu(h)
    h = conv3d(h, np.asarray(state_dict[f"{prefix}.block.3.weight"], dtype=np.float32), np.asarray(state_dict[f"{prefix}.block.3.bias"], dtype=np.float32))
    h = batch_norm_eval(h, f"{prefix}.block.4", state_dict)
    return gelu(x + h)


def mhd_residual_block(x: Array, prefix: str, state_dict: StateDict) -> Array:
    return composite_residual_block(x, prefix, state_dict)


def expand_constants(constants: Array, channels: int, spatial_shape: tuple[int, int, int]) -> Array:
    values = np.asarray(constants, dtype=np.float32).reshape((channels, 1, 1, 1))
    return np.broadcast_to(values, (channels, *spatial_shape)).copy()


def infer_turbulence_classical(x: Array, state_dict: StateDict) -> Array:
    h = gelu(conv3d(np.asarray(x, dtype=np.float32), np.asarray(state_dict["in_proj.weight"], dtype=np.float32), np.asarray(state_dict["in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"blocks.{block_idx}.conv1.weight" in state_dict:
        h = residual_block(h, f"blocks.{block_idx}", state_dict)
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["out_proj.weight"], dtype=np.float32), np.asarray(state_dict["out_proj.bias"], dtype=np.float32))
    return np.asarray(x, dtype=np.float32) + delta


def infer_turbulence_hybrid(x: Array, constants: Array, state_dict: StateDict) -> dict[str, Array]:
    x = np.asarray(x, dtype=np.float32)
    spatial_shape = x.shape[1:]
    cond = expand_constants(np.asarray(constants, dtype=np.float32), 3, spatial_shape)
    h = gelu(conv3d(np.concatenate([x, cond], axis=0), np.asarray(state_dict["flow_backbone.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["flow_backbone.in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"flow_backbone.blocks.{block_idx}.block.0.weight" in state_dict:
        h = composite_residual_block(h, f"flow_backbone.blocks.{block_idx}", state_dict)
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["flow_backbone.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["flow_backbone.out_proj.bias"], dtype=np.float32), padding=1)
    density = x[0:1] + delta[0:1]
    temperature = x[2:3] + delta[1:2]
    vx = x[3:4] + delta[2:3]
    vy = x[4:5] + delta[3:4]
    vz = x[5:6] + delta[4:5]
    z_hat = np.concatenate([density, temperature, vx, vy, vz], axis=0)

    pressure_in = np.concatenate([x, z_hat, cond], axis=0)
    h = gelu(conv3d(pressure_in, np.asarray(state_dict["pressure_head.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["pressure_head.in_proj.bias"], dtype=np.float32), padding=1))
    block_idx = 0
    while f"pressure_head.blocks.{block_idx}.block.0.weight" in state_dict:
        h = composite_residual_block(h, f"pressure_head.blocks.{block_idx}", state_dict)
        block_idx += 1
    delta_logp = conv3d(h, np.asarray(state_dict["pressure_head.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["pressure_head.out_proj.bias"], dtype=np.float32), padding=1)
    pressure_delta_scale = 0.10
    logp_t = np.log(np.clip(x[1:2], 1e-8, None))
    logp_pred = np.clip(logp_t + pressure_delta_scale * np.tanh(delta_logp), -10.0, 10.0)
    pressure = np.exp(logp_pred)
    y_hat = np.concatenate([density, pressure, temperature, vx, vy, vz], axis=0)
    return {"z_hat": z_hat, "pressure": pressure, "y_hat": y_hat}


def divergence_3d(fx: Array, fy: Array, fz: Array) -> Array:
    def spectral_derivative(field: Array, axis: int) -> Array:
        size = field.shape[axis]
        freq = np.fft.fftfreq(size) * (2.0 * np.pi)
        shape = [1] * field.ndim
        shape[axis] = size
        ik = (1j * freq).reshape(shape)
        transformed = np.fft.fftn(field, axes=(0, 1, 2))
        return np.fft.ifftn(ik * transformed, axes=(0, 1, 2)).real.astype(np.float32)

    return spectral_derivative(fx, 0) + spectral_derivative(fy, 1) + spectral_derivative(fz, 2)


def spectral_divergence_free_projection(bx: Array, by: Array, bz: Array) -> tuple[Array, Array, Array]:
    tx = np.fft.fftn(bx, axes=(0, 1, 2))
    ty = np.fft.fftn(by, axes=(0, 1, 2))
    tz = np.fft.fftn(bz, axes=(0, 1, 2))
    depth, height, width = bx.shape
    kx = (2.0 * np.pi) * np.fft.fftfreq(depth).reshape(depth, 1, 1)
    ky = (2.0 * np.pi) * np.fft.fftfreq(height).reshape(1, height, 1)
    kz = (2.0 * np.pi) * np.fft.fftfreq(width).reshape(1, 1, width)
    k2 = kx * kx + ky * ky + kz * kz
    dot = kx * tx + ky * ty + kz * tz
    k2_safe = np.where(k2 == 0, 1.0, k2)
    px = np.where(k2 == 0, tx, tx - kx * dot / k2_safe)
    py = np.where(k2 == 0, ty, ty - ky * dot / k2_safe)
    pz = np.where(k2 == 0, tz, tz - kz * dot / k2_safe)
    return (
        np.fft.ifftn(px, axes=(0, 1, 2)).real.astype(np.float32),
        np.fft.ifftn(py, axes=(0, 1, 2)).real.astype(np.float32),
        np.fft.ifftn(pz, axes=(0, 1, 2)).real.astype(np.float32),
    )


def infer_mhd_classical(x: Array, state_dict: StateDict) -> Array:
    h = gelu(conv3d(np.asarray(x, dtype=np.float32), np.asarray(state_dict["in_proj.weight"], dtype=np.float32), np.asarray(state_dict["in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"blocks.{block_idx}.conv1.weight" in state_dict:
        h = residual_block(h, f"blocks.{block_idx}", state_dict)
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["out_proj.weight"], dtype=np.float32), np.asarray(state_dict["out_proj.bias"], dtype=np.float32))
    return np.asarray(x, dtype=np.float32) + delta


def infer_mhd_hybrid(x: Array, constants: Array, state_dict: StateDict) -> dict[str, Array]:
    x = np.asarray(x, dtype=np.float32)
    rho, bx, by, bz, vx, vy, vz = [x[idx] for idx in range(7)]
    rho_safe = np.clip(rho, 1e-8, None)
    mx, my, mz = rho_safe * vx, rho_safe * vy, rho_safe * vz

    spatial_shape = x.shape[1:]
    cond = expand_constants(np.asarray(constants, dtype=np.float32), 2, spatial_shape)
    h = gelu(conv3d(np.concatenate([x, cond], axis=0), np.asarray(state_dict["transport_backbone.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["transport_backbone.in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"transport_backbone.blocks.{block_idx}.block.0.weight" in state_dict:
        h = mhd_residual_block(h, f"transport_backbone.blocks.{block_idx}", state_dict)
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["transport_backbone.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["transport_backbone.out_proj.bias"], dtype=np.float32))
    rho_next = np.exp(np.log(rho_safe) + 0.10 * np.tanh(delta[0]))
    mx_next = mx + delta[1]
    my_next = my + delta[2]
    mz_next = mz + delta[3]
    denom = np.clip(rho_next, 1e-8, None)
    vx_next, vy_next, vz_next = mx_next / denom, my_next / denom, mz_next / denom

    transported_stack = np.stack([rho_next, bx, by, bz, vx_next, vy_next, vz_next], axis=0)
    h = gelu(conv3d(np.concatenate([x, transported_stack, cond], axis=0), np.asarray(state_dict["induction_head.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["induction_head.in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"induction_head.blocks.{block_idx}.block.0.weight" in state_dict:
        h = mhd_residual_block(h, f"induction_head.blocks.{block_idx}", state_dict)
        block_idx += 1
    delta_b = conv3d(h, np.asarray(state_dict["induction_head.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["induction_head.out_proj.bias"], dtype=np.float32))
    bx_raw = bx + delta_b[0]
    by_raw = by + delta_b[1]
    bz_raw = bz + delta_b[2]
    bx_proj, by_proj, bz_proj = spectral_divergence_free_projection(bx_raw, by_raw, bz_raw)
    y_hat = np.stack([rho_next, bx_proj, by_proj, bz_proj, vx_next, vy_next, vz_next], axis=0)

    h = gelu(conv3d(np.concatenate([y_hat, cond], axis=0), np.asarray(state_dict["joint_corrector.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["joint_corrector.in_proj.bias"], dtype=np.float32)))
    block_idx = 0
    while f"joint_corrector.blocks.{block_idx}.block.0.weight" in state_dict:
        h = mhd_residual_block(h, f"joint_corrector.blocks.{block_idx}", state_dict)
        block_idx += 1
    correction = conv3d(h, np.asarray(state_dict["joint_corrector.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["joint_corrector.out_proj.bias"], dtype=np.float32))
    y_hat = y_hat + 0.05 * np.tanh(correction)
    bx_proj, by_proj, bz_proj = spectral_divergence_free_projection(y_hat[1], y_hat[2], y_hat[3])
    y_hat = np.stack([y_hat[0], bx_proj, by_proj, bz_proj, y_hat[4], y_hat[5], y_hat[6]], axis=0)
    return {
        "transported_rho": rho_next,
        "transported_vx": vx_next,
        "transported_vy": vy_next,
        "transported_vz": vz_next,
        "bx_raw": bx_raw,
        "by_raw": by_raw,
        "bz_raw": bz_raw,
        "bx_proj": bx_proj,
        "by_proj": by_proj,
        "bz_proj": bz_proj,
        "y_hat": y_hat,
    }


def parameter_count_from_state_dict(state_dict: Mapping[str, Array]) -> int:
    total = 0
    for value in state_dict.values():
        shape = getattr(value, "shape", None) or getattr(value, "size", None)
        if shape is None:
            continue
        if isinstance(shape, tuple):
            total += int(np.prod(shape))
        else:
            total += int(shape)
    return total


def architecture_blocks_from_state_dict(state_dict: Mapping[str, Array], family: str) -> list[dict[str, Any]]:
    def shape_of(key: str) -> list[str]:
        value = state_dict[key]
        shape = getattr(value, "shape", None) or getattr(value, "size", None) or ()
        return [str(item) for item in shape]

    def residual_depth(prefix: str, block_index: int) -> int:
        if prefix:
            pattern = f"{prefix}.blocks."
        else:
            pattern = "blocks."
        return len({key.split(".")[block_index] for key in state_dict if key.startswith(pattern)})

    if family == "notebook_classical_turbulence":
        return [
            {"id": "input", "label": "Input state", "tensor_shape": ["6", "D", "H", "W"], "role": "density, pressure, temperature, velocity"},
            {"id": "in_proj", "label": "Conv3D stem", "tensor_shape": shape_of("in_proj.weight")[:2], "role": "lift state to hidden volume"},
            {"id": "residual_stack", "label": "Residual stack", "role": "local transport correction", "depth": residual_depth("", 1)},
            {"id": "out_proj", "label": "Output head", "tensor_shape": ["6", "D", "H", "W"], "role": "residual forecast"},
        ]
    if family == "hybrid_turbulence":
        return [
            {"id": "input_fields", "label": "Input field stack", "tensor_shape": ["6", "D", "H", "W"], "role": "density, pressure, temperature, velocity components"},
            {"id": "conditioning_constants", "label": "Conditioning constants", "tensor_shape": ["3", "D", "H", "W"], "role": "broadcast physical scalars"},
            {"id": "flow_stem", "label": "Flow stem conv", "tensor_shape": shape_of("flow_backbone.in_proj.weight")[:2], "role": "lift field + constants into transport hidden volume"},
            {"id": "flow_backbone", "label": "Flow backbone stack", "role": "predict density, temperature, and velocity corrections", "depth": residual_depth("flow_backbone", 2)},
            {"id": "flow_projection", "label": "Flow delta projection", "tensor_shape": shape_of("flow_backbone.out_proj.weight")[:2], "role": "emit primitive correction deltas"},
            {"id": "transport_latent", "label": "Transport latent state", "tensor_shape": ["5", "D", "H", "W"], "role": "density, temperature, velocity latent bundle"},
            {"id": "pressure_fusion", "label": "Pressure fusion stack", "tensor_shape": ["14", "D", "H", "W"], "role": "original state + latent transport + constants"},
            {"id": "pressure_stem", "label": "Pressure stem conv", "tensor_shape": shape_of("pressure_head.in_proj.weight")[:2], "role": "prepare pressure correction latent"},
            {"id": "pressure_head", "label": "Pressure head stack", "role": "log-pressure correction from transport latent", "depth": residual_depth("pressure_head", 2)},
            {"id": "pressure_projection", "label": "Pressure delta projection", "tensor_shape": shape_of("pressure_head.out_proj.weight")[:2], "role": "emit constrained pressure delta"},
            {"id": "physics_link", "label": "EOS coupling", "role": "pressure and thermodynamic coupling", "parameter": "log_eos_alpha"},
            {"id": "hybrid_output", "label": "Hybrid output projection", "tensor_shape": ["6", "D", "H", "W"], "role": "recompose corrected primitive forecast"},
            {"id": "rollout_loop", "label": "Rollout loop", "tensor_shape": ["6", "D", "H", "W"], "role": "feed corrected state into next forecast step"},
        ]
    if family == "notebook_classical_mhd":
        return [
            {"id": "input", "label": "Primitive MHD state", "tensor_shape": ["7", "D", "H", "W"], "role": "rho, Bx, By, Bz, Vx, Vy, Vz"},
            {"id": "residual_stack", "label": "Residual transport CNN", "role": "classical next-state forecast", "depth": residual_depth("", 1)},
        ]
    return [
        {"id": "input_fields", "label": "Primitive MHD field stack", "tensor_shape": ["7", "D", "H", "W"], "role": "rho, Bx, By, Bz, Vx, Vy, Vz"},
        {"id": "conditioning_constants", "label": "Conditioning constants", "tensor_shape": ["2", "D", "H", "W"], "role": "broadcast plasma/control scalars"},
        {"id": "transport_stem", "label": "Transport stem conv", "tensor_shape": shape_of("transport_backbone.in_proj.weight")[:2], "role": "lift primitive MHD state into transport hidden volume"},
        {"id": "transport_backbone", "label": "Transport backbone stack", "role": "rho and momentum transport update", "depth": residual_depth("transport_backbone", 2)},
        {"id": "transport_projection", "label": "Transport projection", "tensor_shape": shape_of("transport_backbone.out_proj.weight")[:2], "role": "emit rho and momentum deltas"},
        {"id": "transport_state", "label": "Transported primitive state", "tensor_shape": ["7", "D", "H", "W"], "role": "updated rho and velocity with magnetic carry-through"},
        {"id": "induction_fusion", "label": "Induction fusion stack", "tensor_shape": ["16", "D", "H", "W"], "role": "original state + transported state + constants"},
        {"id": "induction_stem", "label": "Induction stem conv", "tensor_shape": shape_of("induction_head.in_proj.weight")[:2], "role": "prepare magnetic update latent"},
        {"id": "induction_head", "label": "Induction head stack", "role": "magnetic update branch", "depth": residual_depth("induction_head", 2)},
        {"id": "induction_projection", "label": "Magnetic delta projection", "tensor_shape": shape_of("induction_head.out_proj.weight")[:2], "role": "emit B-field correction"},
        {"id": "divergence_projection", "label": "Divergence-free projection", "tensor_shape": ["3", "D", "H", "W"], "role": "project magnetic field toward div-free manifold"},
        {"id": "joint_fusion", "label": "Joint correction fusion", "tensor_shape": ["9", "D", "H", "W"], "role": "projected state + constants"},
        {"id": "joint_stem", "label": "Joint corrector stem", "tensor_shape": shape_of("joint_corrector.in_proj.weight")[:2], "role": "lift recomposed state into cleanup latent"},
        {"id": "joint_corrector", "label": "Joint corrector stack", "role": "residual correction with physics-informed cleanup", "depth": residual_depth("joint_corrector", 2)},
        {"id": "joint_projection", "label": "Joint correction projection", "tensor_shape": shape_of("joint_corrector.out_proj.weight")[:2], "role": "emit residual cleanup field"},
        {"id": "hybrid_output", "label": "Hybrid output projection", "tensor_shape": ["7", "D", "H", "W"], "role": "final rho, B, and velocity forecast"},
        {"id": "rollout_loop", "label": "Rollout loop", "tensor_shape": ["7", "D", "H", "W"], "role": "feed corrected MHD state into next forecast step"},
    ]


def _gradient_magnitude(field: Array) -> float:
    gradients = np.gradient(field.astype(np.float32), axis=(0, 1, 2))
    total = np.zeros_like(field, dtype=np.float32)
    for grad in gradients:
        total += grad.astype(np.float32) ** 2
    return float(np.sqrt(total).mean())


def _spectral_energy(field: Array) -> float:
    freq = np.fft.fftn(field.astype(np.float32), axes=(0, 1, 2))
    power = np.abs(freq) ** 2
    return float(np.mean(power))


def _entropy_proxy(field: Array, bins: int = 32) -> float:
    values = field.astype(np.float32).ravel()
    hist, _ = np.histogram(values, bins=bins)
    probs = hist.astype(np.float64) / max(hist.sum(), 1)
    probs = probs[probs > 0]
    if probs.size == 0:
        return 0.0
    return float(-(probs * np.log(probs)).sum())


def _anomaly_score(field: Array) -> float:
    values = field.astype(np.float32)
    mean = float(values.mean())
    std = float(values.std())
    if std <= 1e-8:
        return 0.0
    z = np.abs((values - mean) / std)
    return float(np.mean(z > 2.0))


def _central_slice(field: Array) -> list[list[float]]:
    center = field.shape[0] // 2
    return field[center].astype(np.float32).tolist()


def _channel_activation_record(name: str, tensor: Array, limit: int = 4) -> dict[str, Any]:
    tensor = tensor.astype(np.float32)
    channels = min(limit, tensor.shape[0])
    return {
        "name": name,
        "shape": list(tensor.shape),
        "mean": float(tensor.mean()),
        "std": float(tensor.std()),
        "l2_norm": float(np.linalg.norm(tensor)),
        "channel_slices": [_central_slice(tensor[idx]) for idx in range(channels)],
    }


def _scalar_projection(points: list[dict[str, Any]]) -> dict[str, Any]:
    if not points:
        return {"available": False, "reason": "No latent trajectory points were recorded."}
    matrix = np.asarray([[float(point["mean"]), float(point["std"]), float(point["l2_norm"])] for point in points], dtype=np.float32)
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:2]
    coords = centered @ components.T
    return {
        "available": True,
        "projection_method": "pca_over_activation_statistics",
        "points": [
            {
                **point,
                "x": float(coords[index, 0]),
                "y": float(coords[index, 1] if coords.shape[1] > 1 else 0.0),
            }
            for index, point in enumerate(points)
        ],
        "limitations": [
            "Projection is computed over activation summary statistics, not full hidden tensors.",
        ],
    }


def summarize_input_fields(x: Array, field_names: list[str]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for idx, field_name in enumerate(field_names):
        field = x[idx]
        stats[field_name] = {
            "mean": float(np.mean(field)),
            "variance": float(np.var(field)),
            "gradient_magnitude": _gradient_magnitude(field),
            "spectral_energy": _spectral_energy(field),
            "entropy_proxy": _entropy_proxy(field),
            "anomaly_score": _anomaly_score(field),
        }
    correlations = {}
    for left_idx, left_name in enumerate(field_names):
        for right_idx, right_name in enumerate(field_names[left_idx + 1 :], start=left_idx + 1):
            left = x[left_idx].ravel().astype(np.float32)
            right = x[right_idx].ravel().astype(np.float32)
            if np.std(left) <= 1e-8 or np.std(right) <= 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(left, right)[0, 1])
            correlations[f"{left_name}__{right_name}"] = corr
    return {"fields": stats, "correlations": correlations}


def infer_turbulence_classical_with_trace(x: Array, state_dict: StateDict) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    h = gelu(conv3d(x, np.asarray(state_dict["in_proj.weight"], dtype=np.float32), np.asarray(state_dict["in_proj.bias"], dtype=np.float32)))
    stem = h.copy()
    encoder = _channel_activation_record("conv_stem", h)
    trajectory = [{"step": "stem", "mean": encoder["mean"], "std": encoder["std"], "l2_norm": encoder["l2_norm"]}]
    block_records = []
    block_idx = 0
    while f"blocks.{block_idx}.conv1.weight" in state_dict:
        h = residual_block(h, f"blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"residual_block_{block_idx}", h, limit=2)
        block_records.append(record)
        trajectory.append({"step": f"block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["out_proj.weight"], dtype=np.float32), np.asarray(state_dict["out_proj.bias"], dtype=np.float32))
    y_hat = x + delta
    return {
        "prediction": y_hat,
        "trace": {
            "input_summary": summarize_input_fields(x, ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"]),
            "field_embeddings": {"conv_stem": encoder},
            "encoder_activations": {"conv_stem": encoder, "residual_blocks": block_records},
            "activation_tensors": {"conv_stem": stem, "residual_stack_output": h, "out_proj_delta": delta},
            "latent_state": {"residual_stack_output": _channel_activation_record("residual_stack_output", h)},
            "latent_trajectory": {"stages": trajectory, "pca": _scalar_projection(trajectory)},
            "correction_fields": {
                "baseline_prediction": x,
                "nn_correction": delta,
                "corrected_prediction": y_hat,
            },
            "decoder_activations": {"out_proj_delta": _channel_activation_record("out_proj_delta", delta)},
            "physics_constraints": {"available": False, "reason": "Classical turbulence baseline has no explicit physics constraint layer."},
            "residual_maps": {"prediction_minus_input": delta},
            "per_field_outputs": {name: y_hat[idx] for idx, name in enumerate(["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"])},
            "rollout_state": {"self_rollout_supported": True},
            "failure_signals": {"warning": "No explicit physics constraint path; stability must be inferred from rollout behavior."},
        },
    }


def infer_turbulence_hybrid_with_trace(x: Array, constants: Array, state_dict: StateDict) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    spatial_shape = x.shape[1:]
    cond = expand_constants(np.asarray(constants, dtype=np.float32), 3, spatial_shape)
    stem_input = np.concatenate([x, cond], axis=0)
    h = gelu(conv3d(stem_input, np.asarray(state_dict["flow_backbone.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["flow_backbone.in_proj.bias"], dtype=np.float32)))
    flow_stem = h.copy()
    stem_record = _channel_activation_record("flow_stem", h)
    trajectory = [{"step": "flow_stem", "mean": stem_record["mean"], "std": stem_record["std"], "l2_norm": stem_record["l2_norm"]}]
    flow_records = []
    block_idx = 0
    while f"flow_backbone.blocks.{block_idx}.block.0.weight" in state_dict:
        h = composite_residual_block(h, f"flow_backbone.blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"flow_block_{block_idx}", h, limit=2)
        flow_records.append(record)
        trajectory.append({"step": f"flow_block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["flow_backbone.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["flow_backbone.out_proj.bias"], dtype=np.float32), padding=1)
    density = x[0:1] + delta[0:1]
    temperature = x[2:3] + delta[1:2]
    vx = x[3:4] + delta[2:3]
    vy = x[4:5] + delta[3:4]
    vz = x[5:6] + delta[4:5]
    z_hat = np.concatenate([density, temperature, vx, vy, vz], axis=0)

    pressure_in = np.concatenate([x, z_hat, cond], axis=0)
    h_pressure = gelu(conv3d(pressure_in, np.asarray(state_dict["pressure_head.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["pressure_head.in_proj.bias"], dtype=np.float32), padding=1))
    pressure_records = [_channel_activation_record("pressure_stem", h_pressure)]
    block_idx = 0
    while f"pressure_head.blocks.{block_idx}.block.0.weight" in state_dict:
        h_pressure = composite_residual_block(h_pressure, f"pressure_head.blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"pressure_block_{block_idx}", h_pressure, limit=2)
        pressure_records.append(record)
        trajectory.append({"step": f"pressure_block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    raw_delta_logp = conv3d(h_pressure, np.asarray(state_dict["pressure_head.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["pressure_head.out_proj.bias"], dtype=np.float32), padding=1)
    delta_logp = 0.10 * np.tanh(raw_delta_logp)
    logp_t = np.log(np.clip(x[1:2], 1e-8, None))
    logp_pred = np.clip(logp_t + delta_logp, -10.0, 10.0)
    pressure = np.exp(logp_pred)
    y_hat = np.concatenate([density, pressure, temperature, vx, vy, vz], axis=0)
    baseline_prediction = x.copy()
    correction = y_hat - baseline_prediction
    eos_alpha = float(np.asarray(state_dict.get("log_eos_alpha", 0.0)).reshape(-1)[0]) if "log_eos_alpha" in state_dict else None
    return {
        "prediction": y_hat,
        "trace": {
            "input_summary": summarize_input_fields(x, ["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"]),
            "field_embeddings": {"flow_stem": stem_record},
            "encoder_activations": {"flow_backbone": flow_records, "pressure_head": pressure_records},
            "activation_tensors": {
                "flow_stem": flow_stem,
                "flow_latent": h,
                "pressure_latent": h_pressure,
                "pressure_delta": raw_delta_logp,
            },
            "latent_state": {
                "flow_latent": _channel_activation_record("flow_latent", h),
                "pressure_latent": _channel_activation_record("pressure_latent", h_pressure),
            },
            "latent_trajectory": {"stages": trajectory, "pca": _scalar_projection(trajectory)},
            "correction_fields": {
                "baseline_prediction": baseline_prediction,
                "nn_correction": correction,
                "corrected_prediction": y_hat,
                "flow_prediction": z_hat,
                "pressure_prediction": pressure,
            },
            "decoder_activations": {"pressure_delta": _channel_activation_record("pressure_delta", raw_delta_logp)},
            "physics_constraints": {
                "eos_coupling": {
                    "available": True,
                    "log_eos_alpha": eos_alpha,
                    "pressure_delta_mean": float(delta_logp.mean()),
                }
            },
            "residual_maps": {"prediction_minus_input": correction, "pressure_residual": pressure - x[1:2]},
            "per_field_outputs": {name: y_hat[idx] for idx, name in enumerate(["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"])},
            "rollout_state": {"self_rollout_supported": True},
            "failure_signals": {"pressure_correction_l2": float(np.linalg.norm(pressure - x[1:2]))},
        },
    }


def infer_mhd_classical_with_trace(x: Array, state_dict: StateDict) -> dict[str, Any]:
    x = np.asarray(x, dtype=np.float32)
    h = gelu(conv3d(x, np.asarray(state_dict["in_proj.weight"], dtype=np.float32), np.asarray(state_dict["in_proj.bias"], dtype=np.float32)))
    stem_tensor = h.copy()
    stem = _channel_activation_record("conv_stem", h)
    trajectory = [{"step": "stem", "mean": stem["mean"], "std": stem["std"], "l2_norm": stem["l2_norm"]}]
    block_records = []
    block_idx = 0
    while f"blocks.{block_idx}.conv1.weight" in state_dict:
        h = residual_block(h, f"blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"residual_block_{block_idx}", h, limit=2)
        block_records.append(record)
        trajectory.append({"step": f"block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    delta = conv3d(h, np.asarray(state_dict["out_proj.weight"], dtype=np.float32), np.asarray(state_dict["out_proj.bias"], dtype=np.float32))
    y_hat = x + delta
    div_b = divergence_3d(y_hat[1], y_hat[2], y_hat[3])
    return {
        "prediction": y_hat,
        "trace": {
            "input_summary": summarize_input_fields(x, ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"]),
            "field_embeddings": {"conv_stem": stem},
            "encoder_activations": {"residual_blocks": block_records},
            "activation_tensors": {"conv_stem": stem_tensor, "residual_stack_output": h, "out_proj_delta": delta},
            "latent_state": {"residual_stack_output": _channel_activation_record("residual_stack_output", h)},
            "latent_trajectory": {"stages": trajectory, "pca": _scalar_projection(trajectory)},
            "correction_fields": {"baseline_prediction": x, "nn_correction": delta, "corrected_prediction": y_hat},
            "decoder_activations": {"out_proj_delta": _channel_activation_record("out_proj_delta", delta)},
            "physics_constraints": {"divergence_proxy": float(np.mean(np.abs(div_b)))},
            "residual_maps": {"prediction_minus_input": delta, "divergence_map": div_b},
            "per_field_outputs": {name: y_hat[idx] for idx, name in enumerate(["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"])},
            "rollout_state": {"self_rollout_supported": True},
            "failure_signals": {"divergence_proxy": float(np.mean(np.abs(div_b)))},
        },
    }


def infer_mhd_hybrid_with_trace(x: Array, constants: Array, state_dict: StateDict) -> dict[str, Any]:
    out = infer_mhd_hybrid(x, constants, state_dict)
    x = np.asarray(x, dtype=np.float32)
    spatial_shape = x.shape[1:]
    cond = expand_constants(np.asarray(constants, dtype=np.float32), 2, spatial_shape)
    rho, bx, by, bz, vx, vy, vz = [x[idx] for idx in range(7)]
    rho_safe = np.clip(rho, 1e-8, None)
    mx, my, mz = rho_safe * vx, rho_safe * vy, rho_safe * vz

    h_transport = gelu(conv3d(np.concatenate([x, cond], axis=0), np.asarray(state_dict["transport_backbone.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["transport_backbone.in_proj.bias"], dtype=np.float32)))
    transport_records = [_channel_activation_record("transport_stem", h_transport)]
    trajectory = [{"step": "transport_stem", "mean": transport_records[0]["mean"], "std": transport_records[0]["std"], "l2_norm": transport_records[0]["l2_norm"]}]
    block_idx = 0
    while f"transport_backbone.blocks.{block_idx}.block.0.weight" in state_dict:
        h_transport = mhd_residual_block(h_transport, f"transport_backbone.blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"transport_block_{block_idx}", h_transport, limit=2)
        transport_records.append(record)
        trajectory.append({"step": f"transport_block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    delta_transport = conv3d(h_transport, np.asarray(state_dict["transport_backbone.out_proj.weight"], dtype=np.float32), np.asarray(state_dict["transport_backbone.out_proj.bias"], dtype=np.float32))
    rho_next = np.exp(np.log(rho_safe) + 0.10 * np.tanh(delta_transport[0]))
    mx_next = mx + delta_transport[1]
    my_next = my + delta_transport[2]
    mz_next = mz + delta_transport[3]
    denom = np.clip(rho_next, 1e-8, None)
    vx_next, vy_next, vz_next = mx_next / denom, my_next / denom, mz_next / denom
    transported_stack = np.stack([rho_next, bx, by, bz, vx_next, vy_next, vz_next], axis=0)

    h_induction = gelu(conv3d(np.concatenate([x, transported_stack, cond], axis=0), np.asarray(state_dict["induction_head.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["induction_head.in_proj.bias"], dtype=np.float32)))
    induction_records = [_channel_activation_record("induction_stem", h_induction)]
    block_idx = 0
    while f"induction_head.blocks.{block_idx}.block.0.weight" in state_dict:
        h_induction = mhd_residual_block(h_induction, f"induction_head.blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"induction_block_{block_idx}", h_induction, limit=2)
        induction_records.append(record)
        trajectory.append({"step": f"induction_block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    h_corrector = gelu(conv3d(np.concatenate([out["y_hat"], cond], axis=0), np.asarray(state_dict["joint_corrector.in_proj.weight"], dtype=np.float32), np.asarray(state_dict["joint_corrector.in_proj.bias"], dtype=np.float32)))
    corrector_records = [_channel_activation_record("corrector_stem", h_corrector)]
    block_idx = 0
    while f"joint_corrector.blocks.{block_idx}.block.0.weight" in state_dict:
        h_corrector = mhd_residual_block(h_corrector, f"joint_corrector.blocks.{block_idx}", state_dict)
        record = _channel_activation_record(f"corrector_block_{block_idx}", h_corrector, limit=2)
        corrector_records.append(record)
        trajectory.append({"step": f"corrector_block_{block_idx}", "mean": record["mean"], "std": record["std"], "l2_norm": record["l2_norm"]})
        block_idx += 1
    baseline_prediction = np.stack([rho_next, out["bx_proj"], out["by_proj"], out["bz_proj"], vx_next, vy_next, vz_next], axis=0)
    correction = out["y_hat"] - baseline_prediction
    div_raw = divergence_3d(out["bx_raw"], out["by_raw"], out["bz_raw"])
    div_proj = divergence_3d(out["bx_proj"], out["by_proj"], out["bz_proj"])
    div_final = divergence_3d(out["y_hat"][1], out["y_hat"][2], out["y_hat"][3])
    return {
        "prediction": out["y_hat"],
        "trace": {
            "input_summary": summarize_input_fields(x, ["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"]),
            "field_embeddings": {"transport_stem": transport_records[0], "induction_stem": induction_records[0]},
            "encoder_activations": {
                "transport_backbone": transport_records,
                "induction_head": induction_records,
                "joint_corrector": corrector_records,
            },
            "activation_tensors": {
                "transport_latent": h_transport,
                "induction_latent": h_induction,
                "corrector_latent": h_corrector,
                "corrected_prediction": out["y_hat"],
            },
            "latent_state": {
                "transport_latent": _channel_activation_record("transport_latent", h_transport),
                "induction_latent": _channel_activation_record("induction_latent", h_induction),
                "corrector_latent": _channel_activation_record("corrector_latent", h_corrector),
            },
            "latent_trajectory": {"stages": trajectory, "pca": _scalar_projection(trajectory)},
            "correction_fields": {
                "baseline_prediction": baseline_prediction,
                "nn_correction": correction,
                "corrected_prediction": out["y_hat"],
                "transport_prediction": transported_stack,
                "magnetic_projection_prediction": np.stack([rho_next, out["bx_proj"], out["by_proj"], out["bz_proj"], vx_next, vy_next, vz_next], axis=0),
            },
            "decoder_activations": {"joint_corrector_output": _channel_activation_record("joint_corrector_output", correction)},
            "physics_constraints": {
                "divergence_before_projection": float(np.mean(np.abs(div_raw))),
                "divergence_after_projection": float(np.mean(np.abs(div_proj))),
                "divergence_after_correction": float(np.mean(np.abs(div_final))),
            },
            "residual_maps": {
                "prediction_minus_input": out["y_hat"] - x,
                "projection_delta_bx": out["bx_proj"] - out["bx_raw"],
                "divergence_map_after_projection": div_proj,
            },
            "per_field_outputs": {name: out["y_hat"][idx] for idx, name in enumerate(["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"])},
            "rollout_state": {"self_rollout_supported": True},
            "failure_signals": {
                "divergence_growth": float(np.mean(np.abs(div_final))),
                "correction_norm": float(np.linalg.norm(correction)),
            },
        },
    }
