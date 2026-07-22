from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(torch, "fx"):
    torch.fx.wrap("safe_log_positive")
    torch.fx.wrap("build_conservative_transport_state")
    torch.fx.wrap("primitive_to_momentum")
    torch.fx.wrap("momentum_to_velocity")
    torch.fx.wrap("pack_primitive_state")
    torch.fx.wrap("spectral_divergence_free_projection")
    torch.fx.wrap("unpack_primitive_state")


@dataclass
class OperatorComponentContract:
    name: str
    role: str
    input_shape: tuple[Any, ...]
    output_shape: tuple[Any, ...]
    parameter_count: int
    field_semantics: list[str]
    physics_role: str
    activation_summary: dict[str, Any]
    visualization_hooks: list[str]


def _parameter_count(module: nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in module.parameters())


def _activation_summary(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "mean": float(tensor.mean().detach().cpu()),
        "std": float(tensor.std().detach().cpu()),
        "l2_norm": float(torch.linalg.vector_norm(tensor).detach().cpu()),
    }


def _stage_record(name: str, tensor: torch.Tensor, step: int) -> dict[str, Any]:
    summary = _activation_summary(tensor)
    return {
        "name": name,
        "step": step,
        "mean": summary["mean"],
        "std": summary["std"],
        "l2_norm": summary["l2_norm"],
        "activation_summary": summary,
    }


def _component_contract(
    module: nn.Module,
    *,
    name: str,
    role: str,
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    field_semantics: list[str],
    physics_role: str,
    visualization_hooks: list[str],
) -> OperatorComponentContract:
    return OperatorComponentContract(
        name=name,
        role=role,
        input_shape=tuple(input_tensor.shape),
        output_shape=tuple(output_tensor.shape),
        parameter_count=_parameter_count(module),
        field_semantics=field_semantics,
        physics_role=physics_role,
        activation_summary=_activation_summary(output_tensor),
        visualization_hooks=visualization_hooks,
    )


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm3d(channels)
        self.norm2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        return F.gelu(x + h)


class TGCForecaster3D(nn.Module):
    def __init__(self, in_ch: int = 6, hidden: int = 32, depth: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Conv3d(in_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, in_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x))
        for block in self.blocks:
            h = block(h)
        return x + self.out_proj(h)

    def forward_with_trace(self, x: torch.Tensor) -> dict[str, Any]:
        stem = F.gelu(self.in_proj(x))
        block_states = []
        h = stem
        for index, block in enumerate(self.blocks):
            h = block(h)
            block_states.append(_stage_record(f"residual_block_{index}", h, index))
        delta = self.out_proj(h)
        prediction = x + delta
        return {
            "prediction": prediction,
            "trace": {
                "input_summary": {"shape": tuple(x.shape)},
                "field_embeddings": {"conv_stem": _activation_summary(stem)},
                "encoder_activations": {"conv_stem": stem, "residual_blocks": block_states},
                "activation_tensors": {"conv_stem": stem, "residual_stack_output": h, "out_proj_delta": delta},
                "latent_state": {"residual_stack": h},
                "latent_trajectory": {"stages": block_states},
                "correction_fields": {
                    "baseline_prediction": x,
                    "nn_correction": delta,
                    "corrected_prediction": prediction,
                },
                "decoder_activations": {"out_proj": delta},
                "physics_constraints": {},
                "residual_maps": {"prediction_minus_input": delta},
                "per_field_outputs": prediction,
                "rollout_state": {},
                "failure_signals": {},
                "components": [
                    _component_contract(self.in_proj, name="InputFieldEncoder", role="lift primitive fields into hidden transport volume", input_tensor=x, output_tensor=stem, field_semantics=["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"], physics_role="field encoding", visualization_hooks=["conv_stem", "field_embeddings"]).__dict__,
                    _component_contract(self.out_proj, name="RolloutIntegrator", role="convert hidden transport state into residual next-step update", input_tensor=h, output_tensor=prediction, field_semantics=["density", "pressure", "temperature", "velocity_x", "velocity_y", "velocity_z"], physics_role="residual forecast", visualization_hooks=["correction_fields", "per_field_outputs"]).__dict__,
                ],
            },
        }


class CompositeResidualBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class FlowBackbone3D(nn.Module):
    def __init__(self, in_ch: int = 6, cond_ch: int = 3, hidden: int = 48, depth: int = 5) -> None:
        super().__init__()
        self.in_proj = nn.Conv3d(in_ch + cond_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([CompositeResidualBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, 5, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, constants: torch.Tensor) -> torch.Tensor:
        batch, _, depth, height, width = x.shape
        c = constants[:, :, None, None, None].expand(batch, 3, depth, height, width)
        h = F.gelu(self.in_proj(torch.cat([x, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        delta = self.out_proj(h)
        density = x[:, 0:1] + delta[:, 0:1]
        temperature = x[:, 2:3] + delta[:, 1:2]
        vx = x[:, 3:4] + delta[:, 2:3]
        vy = x[:, 4:5] + delta[:, 3:4]
        vz = x[:, 5:6] + delta[:, 4:5]
        return torch.cat([density, temperature, vx, vy, vz], dim=1)


def safe_log_positive(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.log(torch.clamp(x, min=eps))


class PressureHead3D(nn.Module):
    def __init__(
        self,
        x_in_ch: int = 6,
        z_in_ch: int = 5,
        cond_ch: int = 3,
        hidden: int = 32,
        depth: int = 3,
        pressure_delta_scale: float = 0.10,
        logp_min: float = -10.0,
        logp_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Conv3d(x_in_ch + z_in_ch + cond_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([CompositeResidualBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, 1, kernel_size=3, padding=1)
        self.pressure_delta_scale = float(pressure_delta_scale)
        self.logp_min = float(logp_min)
        self.logp_max = float(logp_max)

    def forward(self, x: torch.Tensor, constants: torch.Tensor, z_hat: torch.Tensor, pressure_eps: float = 1e-8) -> torch.Tensor:
        batch, _, depth, height, width = x.shape
        c = constants[:, :, None, None, None].expand(batch, 3, depth, height, width)
        h = F.gelu(self.in_proj(torch.cat([x, z_hat, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        delta_logp = self.pressure_delta_scale * torch.tanh(self.out_proj(h))
        logp_t = safe_log_positive(x[:, 1:2], eps=pressure_eps)
        logp_pred = torch.clamp(logp_t + delta_logp, min=self.logp_min, max=self.logp_max)
        return torch.exp(logp_pred)


class CompositeHybridPINN3D(nn.Module):
    def __init__(
        self,
        flow_hidden: int = 48,
        flow_depth: int = 5,
        pressure_hidden: int = 32,
        pressure_depth: int = 3,
        pressure_delta_scale: float = 0.10,
        logp_min: float = -10.0,
        logp_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.flow_backbone = FlowBackbone3D(hidden=flow_hidden, depth=flow_depth)
        self.pressure_head = PressureHead3D(
            hidden=pressure_hidden,
            depth=pressure_depth,
            pressure_delta_scale=pressure_delta_scale,
            logp_min=logp_min,
            logp_max=logp_max,
        )
        self.log_eos_alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, constants: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_hat = self.flow_backbone(x, constants)
        p_hat = self.pressure_head(x, constants, z_hat)
        density = z_hat[:, 0:1]
        temperature = z_hat[:, 1:2]
        vx = z_hat[:, 2:3]
        vy = z_hat[:, 3:4]
        vz = z_hat[:, 4:5]
        y_hat = torch.cat([density, p_hat, temperature, vx, vy, vz], dim=1)
        return z_hat, p_hat, y_hat

    def forward_with_trace(self, x: torch.Tensor, constants: torch.Tensor) -> dict[str, Any]:
        z_hat = self.flow_backbone(x, constants)
        p_hat = self.pressure_head(x, constants, z_hat)
        density = z_hat[:, 0:1]
        temperature = z_hat[:, 1:2]
        vx = z_hat[:, 2:3]
        vy = z_hat[:, 3:4]
        vz = z_hat[:, 4:5]
        y_hat = torch.cat([density, p_hat, temperature, vx, vy, vz], dim=1)
        correction = y_hat - x
        return {
            "prediction": y_hat,
            "trace": {
                "input_summary": {"shape": tuple(x.shape), "constants_shape": tuple(constants.shape)},
                "field_embeddings": {"flow_backbone": _activation_summary(z_hat)},
                "encoder_activations": {"flow_backbone": z_hat, "pressure_head": p_hat},
                "activation_tensors": {
                    "flow_stem": z_hat,
                    "flow_latent": z_hat,
                    "pressure_latent": p_hat,
                    "pressure_delta": p_hat - x[:, 1:2],
                },
                "latent_state": {"flow_latent": z_hat, "pressure_latent": p_hat},
                "latent_trajectory": {"stages": [_stage_record("flow_backbone", z_hat, 0), _stage_record("pressure_head", p_hat, 1)]},
                "correction_fields": {
                    "baseline_prediction": x,
                    "nn_correction": correction,
                    "corrected_prediction": y_hat,
                },
                "decoder_activations": {"hybrid_output": y_hat},
                "physics_constraints": {"log_eos_alpha": float(self.log_eos_alpha.detach().cpu())},
                "residual_maps": {"prediction_minus_input": correction, "pressure_delta": p_hat - x[:, 1:2]},
                "per_field_outputs": y_hat,
                "rollout_state": {},
                "failure_signals": {},
                "components": [
                    _component_contract(self.flow_backbone, name="PhysicsLatentOperator", role="encode and transport flow-related primitive fields", input_tensor=x, output_tensor=z_hat, field_semantics=["density", "temperature", "velocity_x", "velocity_y", "velocity_z"], physics_role="latent transport", visualization_hooks=["latent_state", "operator_flow"]).__dict__,
                    _component_contract(self.pressure_head, name="ConstraintProjectionLayer", role="inject EOS-aware pressure correction", input_tensor=z_hat, output_tensor=p_hat, field_semantics=["pressure"], physics_role="pressure / EOS coupling", visualization_hooks=["physics_constraints", "correction_fields"]).__dict__,
                ],
            },
        }


class MHDClassicalForecaster3D(nn.Module):
    def __init__(self, in_ch: int = 7, hidden: int = 32, depth: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Conv3d(in_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, in_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x))
        for block in self.blocks:
            h = block(h)
        return x + self.out_proj(h)

    def forward_with_trace(self, x: torch.Tensor) -> dict[str, Any]:
        stem = F.gelu(self.in_proj(x))
        block_states = []
        h = stem
        for index, block in enumerate(self.blocks):
            h = block(h)
            block_states.append(_stage_record(f"residual_block_{index}", h, index))
        delta = self.out_proj(h)
        prediction = x + delta
        return {
            "prediction": prediction,
            "trace": {
                "input_summary": {"shape": tuple(x.shape)},
                "field_embeddings": {"conv_stem": _activation_summary(stem)},
                "encoder_activations": {"conv_stem": stem, "residual_blocks": block_states},
                "activation_tensors": {"conv_stem": stem, "residual_stack_output": h, "out_proj_delta": delta},
                "latent_state": {"residual_stack": h},
                "latent_trajectory": {"stages": block_states},
                "correction_fields": {"baseline_prediction": x, "nn_correction": delta, "corrected_prediction": prediction},
                "decoder_activations": {"out_proj": delta},
                "physics_constraints": {},
                "residual_maps": {"prediction_minus_input": delta},
                "per_field_outputs": prediction,
                "rollout_state": {},
                "failure_signals": {},
                "components": [
                    _component_contract(self.in_proj, name="InputFieldEncoder", role="lift primitive MHD state into hidden transport volume", input_tensor=x, output_tensor=stem, field_semantics=["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"], physics_role="field encoding", visualization_hooks=["field_embeddings"]).__dict__,
                    _component_contract(self.out_proj, name="ClassicalBaselineOperator", role="forecast next primitive MHD state directly", input_tensor=h, output_tensor=prediction, field_semantics=["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"], physics_role="classical residual operator", visualization_hooks=["correction_fields"]).__dict__,
                ],
            },
        }


def _spectral_derivative_3d(field: torch.Tensor, axis: int) -> torch.Tensor:
    size = field.shape[axis]
    freq = torch.fft.fftfreq(size, d=1.0, device=field.device, dtype=field.dtype) * (2.0 * torch.pi)
    shape = [1] * field.ndim
    shape[axis] = size
    ik = (1j * freq).reshape(shape)
    transformed = torch.fft.fftn(field, dim=(1, 2, 3))
    derived = torch.fft.ifftn(ik * transformed, dim=(1, 2, 3)).real
    return derived


def divergence_3d(fx: torch.Tensor, fy: torch.Tensor, fz: torch.Tensor) -> torch.Tensor:
    return _spectral_derivative_3d(fx, 1) + _spectral_derivative_3d(fy, 2) + _spectral_derivative_3d(fz, 3)


def spectral_divergence_free_projection(bx: torch.Tensor, by: torch.Tensor, bz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    transformed_x = torch.fft.fftn(bx, dim=(1, 2, 3))
    transformed_y = torch.fft.fftn(by, dim=(1, 2, 3))
    transformed_z = torch.fft.fftn(bz, dim=(1, 2, 3))
    _, depth, height, width = bx.shape
    kx = (2.0 * torch.pi) * torch.fft.fftfreq(depth, d=1.0, device=bx.device, dtype=bx.dtype).reshape(1, depth, 1, 1)
    ky = (2.0 * torch.pi) * torch.fft.fftfreq(height, d=1.0, device=bx.device, dtype=bx.dtype).reshape(1, 1, height, 1)
    kz = (2.0 * torch.pi) * torch.fft.fftfreq(width, d=1.0, device=bx.device, dtype=bx.dtype).reshape(1, 1, 1, width)
    k2 = kx * kx + ky * ky + kz * kz
    dot = kx * transformed_x + ky * transformed_y + kz * transformed_z
    k2_safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
    projected_x = transformed_x - kx * dot / k2_safe
    projected_y = transformed_y - ky * dot / k2_safe
    projected_z = transformed_z - kz * dot / k2_safe
    projected_x = torch.where(k2 == 0, transformed_x, projected_x)
    projected_y = torch.where(k2 == 0, transformed_y, projected_y)
    projected_z = torch.where(k2 == 0, transformed_z, projected_z)
    return (
        torch.fft.ifftn(projected_x, dim=(1, 2, 3)).real,
        torch.fft.ifftn(projected_y, dim=(1, 2, 3)).real,
        torch.fft.ifftn(projected_z, dim=(1, 2, 3)).real,
    )


def primitive_to_momentum(rho: torch.Tensor, vx: torch.Tensor, vy: torch.Tensor, vz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return rho * vx, rho * vy, rho * vz


def momentum_to_velocity(rho: torch.Tensor, mx: torch.Tensor, my: torch.Tensor, mz: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    denom = torch.clamp(rho, min=eps)
    return mx / denom, my / denom, mz / denom


def pack_primitive_state(rho: torch.Tensor, bx: torch.Tensor, by: torch.Tensor, bz: torch.Tensor, vx: torch.Tensor, vy: torch.Tensor, vz: torch.Tensor) -> torch.Tensor:
    return torch.stack([rho, bx, by, bz, vx, vy, vz], dim=1)


FIELD_TO_INDEX_MHD = {
    "density": 0,
    "magnetic_field_x": 1,
    "magnetic_field_y": 2,
    "magnetic_field_z": 3,
    "velocity_x": 4,
    "velocity_y": 5,
    "velocity_z": 6,
}


def unpack_primitive_state(x: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "rho": x[:, FIELD_TO_INDEX_MHD["density"]],
        "bx": x[:, FIELD_TO_INDEX_MHD["magnetic_field_x"]],
        "by": x[:, FIELD_TO_INDEX_MHD["magnetic_field_y"]],
        "bz": x[:, FIELD_TO_INDEX_MHD["magnetic_field_z"]],
        "vx": x[:, FIELD_TO_INDEX_MHD["velocity_x"]],
        "vy": x[:, FIELD_TO_INDEX_MHD["velocity_y"]],
        "vz": x[:, FIELD_TO_INDEX_MHD["velocity_z"]],
    }


def build_conservative_transport_state(x: torch.Tensor, eps: float = 1e-8) -> dict[str, torch.Tensor]:
    primitive = unpack_primitive_state(x)
    rho = torch.clamp(primitive["rho"], min=eps)
    mx, my, mz = primitive_to_momentum(rho, primitive["vx"], primitive["vy"], primitive["vz"])
    return {
        "rho": rho,
        "mx": mx,
        "my": my,
        "mz": mz,
        "bx": primitive["bx"],
        "by": primitive["by"],
        "bz": primitive["bz"],
    }


class MHDResidualConvBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class TransportBackboneMHD3D(nn.Module):
    def __init__(self, in_ch: int = 7, cond_ch: int = 2, hidden: int = 48, depth: int = 5) -> None:
        super().__init__()
        self.in_proj = nn.Conv3d(in_ch + cond_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([MHDResidualConvBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, 4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, constants: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, depth, height, width = x.shape
        c = constants[:, :, None, None, None].expand(batch, 2, depth, height, width)
        base = build_conservative_transport_state(x)
        h = F.gelu(self.in_proj(torch.cat([x, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        delta = self.out_proj(h)
        log_rho = torch.log(torch.clamp(base["rho"], min=1e-8)) + 0.10 * torch.tanh(delta[:, 0])
        rho_next = torch.exp(log_rho)
        mx_next = base["mx"] + delta[:, 1]
        my_next = base["my"] + delta[:, 2]
        mz_next = base["mz"] + delta[:, 3]
        vx, vy, vz = momentum_to_velocity(rho_next, mx_next, my_next, mz_next)
        return {"rho": rho_next, "mx": mx_next, "my": my_next, "mz": mz_next, "vx": vx, "vy": vy, "vz": vz}


class InductionHead3D(nn.Module):
    def __init__(self, x_in_ch: int = 7, trans_ch: int = 7, cond_ch: int = 2, hidden: int = 40, depth: int = 4) -> None:
        super().__init__()
        total_in = x_in_ch + trans_ch + cond_ch
        self.in_proj = nn.Conv3d(total_in, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([MHDResidualConvBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, 3, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, transported: dict[str, torch.Tensor], constants: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, depth, height, width = x.shape
        c = constants[:, :, None, None, None].expand(batch, 2, depth, height, width)
        primitive = unpack_primitive_state(x)
        transported_stack = torch.stack(
            [
                transported["rho"],
                primitive["bx"],
                primitive["by"],
                primitive["bz"],
                transported["vx"],
                transported["vy"],
                transported["vz"],
            ],
            dim=1,
        )
        h = F.gelu(self.in_proj(torch.cat([x, transported_stack, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        delta_b = self.out_proj(h)
        bx_raw = primitive["bx"] + delta_b[:, 0]
        by_raw = primitive["by"] + delta_b[:, 1]
        bz_raw = primitive["bz"] + delta_b[:, 2]
        bx, by, bz = spectral_divergence_free_projection(bx_raw, by_raw, bz_raw)
        return {"bx_raw": bx_raw, "by_raw": by_raw, "bz_raw": bz_raw, "bx": bx, "by": by, "bz": bz}


class JointCorrector3D(nn.Module):
    def __init__(self, in_ch: int = 7, cond_ch: int = 2, hidden: int = 24, depth: int = 2, scale: float = 0.05) -> None:
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Conv3d(in_ch + cond_ch, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([MHDResidualConvBlock3D(hidden) for _ in range(depth)])
        self.out_proj = nn.Conv3d(hidden, 7, kernel_size=3, padding=1)

    def forward(self, y_hat: torch.Tensor, constants: torch.Tensor) -> torch.Tensor:
        batch, _, depth, height, width = y_hat.shape
        c = constants[:, :, None, None, None].expand(batch, 2, depth, height, width)
        h = F.gelu(self.in_proj(torch.cat([y_hat, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        delta = self.out_proj(h)
        return y_hat + self.scale * torch.tanh(delta)


class CompositeHybridMHDPINN3D(nn.Module):
    def __init__(
        self,
        transport_hidden: int = 48,
        transport_depth: int = 5,
        induction_hidden: int = 40,
        induction_depth: int = 4,
        corrector_hidden: int = 24,
        corrector_depth: int = 2,
    ) -> None:
        super().__init__()
        self.transport_backbone = TransportBackboneMHD3D(hidden=transport_hidden, depth=transport_depth)
        self.induction_head = InductionHead3D(hidden=induction_hidden, depth=induction_depth)
        self.joint_corrector = JointCorrector3D(hidden=corrector_hidden, depth=corrector_depth, scale=0.05)

    def forward(self, x: torch.Tensor, constants: torch.Tensor, apply_corrector: bool = True) -> dict[str, torch.Tensor]:
        transported = self.transport_backbone(x, constants)
        magnetic = self.induction_head(x, transported, constants)
        y_hat = pack_primitive_state(
            transported["rho"],
            magnetic["bx"],
            magnetic["by"],
            magnetic["bz"],
            transported["vx"],
            transported["vy"],
            transported["vz"],
        )
        if apply_corrector:
            y_hat = self.joint_corrector(y_hat, constants)
            bx = y_hat[:, FIELD_TO_INDEX_MHD["magnetic_field_x"]]
            by = y_hat[:, FIELD_TO_INDEX_MHD["magnetic_field_y"]]
            bz = y_hat[:, FIELD_TO_INDEX_MHD["magnetic_field_z"]]
            bx, by, bz = spectral_divergence_free_projection(bx, by, bz)
            y_hat = pack_primitive_state(
                y_hat[:, FIELD_TO_INDEX_MHD["density"]],
                bx,
                by,
                bz,
                y_hat[:, FIELD_TO_INDEX_MHD["velocity_x"]],
                y_hat[:, FIELD_TO_INDEX_MHD["velocity_y"]],
                y_hat[:, FIELD_TO_INDEX_MHD["velocity_z"]],
            )
        return {
            "transported_rho": transported["rho"],
            "transported_mx": transported["mx"],
            "transported_my": transported["my"],
            "transported_mz": transported["mz"],
            "transported_vx": transported["vx"],
            "transported_vy": transported["vy"],
            "transported_vz": transported["vz"],
            "bx_raw": magnetic["bx_raw"],
            "by_raw": magnetic["by_raw"],
            "bz_raw": magnetic["bz_raw"],
            "bx_proj": magnetic["bx"],
            "by_proj": magnetic["by"],
            "bz_proj": magnetic["bz"],
            "y_hat": y_hat,
        }

    def forward_with_trace(self, x: torch.Tensor, constants: torch.Tensor, apply_corrector: bool = True) -> dict[str, Any]:
        model_out = self.forward(x, constants, apply_corrector=apply_corrector)
        baseline = pack_primitive_state(
            model_out["transported_rho"],
            model_out["bx_proj"],
            model_out["by_proj"],
            model_out["bz_proj"],
            model_out["transported_vx"],
            model_out["transported_vy"],
            model_out["transported_vz"],
        )
        correction = model_out["y_hat"] - baseline
        return {
            "prediction": model_out["y_hat"],
            "trace": {
                "input_summary": {"shape": tuple(x.shape), "constants_shape": tuple(constants.shape)},
                "field_embeddings": {
                    "transport": _activation_summary(model_out["transported_rho"]),
                    "magnetic_projection": _activation_summary(model_out["bx_proj"]),
                },
                "encoder_activations": {
                    "transport_backbone": model_out["transported_rho"],
                    "induction_head": model_out["bx_proj"],
                },
                "latent_state": {
                    "transport_state": baseline,
                    "corrected_state": model_out["y_hat"],
                },
                "latent_trajectory": {
                    "stages": [
                        _stage_record("transport_backbone", baseline, 0),
                        _stage_record("joint_corrector", model_out["y_hat"], 1),
                    ]
                },
                "activation_tensors": {
                    "transport_state": baseline,
                    "transport_density": model_out["transported_rho"],
                    "projected_bx": model_out["bx_proj"],
                    "joint_correction": correction,
                    "corrected_state": model_out["y_hat"],
                },
                "correction_fields": {
                    "baseline_prediction": baseline,
                    "nn_correction": correction,
                    "corrected_prediction": model_out["y_hat"],
                },
                "decoder_activations": {"joint_corrector_output": correction},
                "physics_constraints": {
                    "divergence_before_projection": float(divergence_3d(model_out["bx_raw"], model_out["by_raw"], model_out["bz_raw"]).abs().mean().detach().cpu()),
                    "divergence_after_projection": float(divergence_3d(model_out["bx_proj"], model_out["by_proj"], model_out["bz_proj"]).abs().mean().detach().cpu()),
                },
                "residual_maps": {"prediction_minus_input": model_out["y_hat"] - x},
                "per_field_outputs": model_out["y_hat"],
                "rollout_state": {},
                "failure_signals": {},
                "components": [
                    _component_contract(self.transport_backbone, name="PhysicsLatentOperator", role="advance density and momentum through learned transport", input_tensor=x, output_tensor=baseline, field_semantics=["density", "velocity_x", "velocity_y", "velocity_z"], physics_role="transport update", visualization_hooks=["latent_state", "rollout_state"]).__dict__,
                    _component_contract(self.induction_head, name="ConstraintProjectionLayer", role="update magnetic field then project toward divergence-free state", input_tensor=baseline, output_tensor=baseline[:, 1:4], field_semantics=["magnetic_field_x", "magnetic_field_y", "magnetic_field_z"], physics_role="magnetic projection", visualization_hooks=["physics_constraints", "correction_fields"]).__dict__,
                    _component_contract(self.joint_corrector, name="NeuralCorrectionHead", role="inject learned residual cleanup after projection", input_tensor=baseline, output_tensor=model_out["y_hat"], field_semantics=["density", "magnetic_field_x", "magnetic_field_y", "magnetic_field_z", "velocity_x", "velocity_y", "velocity_z"], physics_role="joint correction", visualization_hooks=["correction_fields", "failure_signals"]).__dict__,
                ],
            },
        }


@dataclass
class ArchitectureSpec:
    model_id: str
    title: str
    family: str
    input_fields: list[str]
    output_fields: list[str]
    parameter_count: int
    blocks: list[dict[str, object]]
    notes: list[str]
