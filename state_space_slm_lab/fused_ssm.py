from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def triton_active_for(x: torch.Tensor) -> bool:
    return bool(HAS_TRITON and x.is_cuda)


def resident_ssm_forward_reference(
    M: torch.Tensor,
    U: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    Dskip: torch.Tensor,
    Gate: torch.Tensor,
    Residual: torch.Tensor,
    dt: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable PyTorch semantic reference.

    M, U, Gate, Residual:
        [N, D] or [B, D]

    A, B, C, Dskip:
        [D]
    """
    alpha = torch.exp(dt * A).view(1, -1)
    M_next = alpha * M + B.view(1, -1) * U
    Y = C.view(1, -1) * M_next + Dskip.view(1, -1) * U
    S = torch.sigmoid(Gate)
    OUT = Residual + S * Y
    return OUT, M_next


def resident_ssm_backward_reference(
    grad_out: torch.Tensor,
    grad_m_next_external: Optional[torch.Tensor],
    M: torch.Tensor,
    U: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    Dskip: torch.Tensor,
    Gate: torch.Tensor,
    dt: float,
):
    alpha = torch.exp(dt * A).view(1, -1)

    M_next = alpha * M + B.view(1, -1) * U
    Y = C.view(1, -1) * M_next + Dskip.view(1, -1) * U
    S = torch.sigmoid(Gate)

    dResidual = grad_out
    dY = grad_out * S
    dGate = grad_out * Y * S * (1.0 - S)

    dC_elem = dY * M_next
    dD_elem = dY * U

    dM_next = dY * C.view(1, -1)

    if grad_m_next_external is not None:
        dM_next = dM_next + grad_m_next_external

    dM = dM_next * alpha
    dA_elem = dM_next * M * dt * alpha
    dB_elem = dM_next * U
    dU = dY * Dskip.view(1, -1) + dM_next * B.view(1, -1)

    dA = dA_elem.sum(dim=0)
    dB = dB_elem.sum(dim=0)
    dC = dC_elem.sum(dim=0)
    dD = dD_elem.sum(dim=0)

    return dM, dU, dA, dB, dC, dD, dGate, dResidual


if HAS_TRITON:

    @triton.jit
    def _resident_ssm_fwd_kernel(
        M, U, A, B, C, DSKIP, GATE, RESID, OUT, M_NEXT,
        TOTAL: tl.constexpr,
        D: tl.constexpr,
        DT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        d_idx = offs % D

        m = tl.load(M + offs, mask=mask, other=0.0)
        u = tl.load(U + offs, mask=mask, other=0.0)
        gate = tl.load(GATE + offs, mask=mask, other=0.0)
        resid = tl.load(RESID + offs, mask=mask, other=0.0)

        a = tl.load(A + d_idx, mask=mask, other=0.0)
        b = tl.load(B + d_idx, mask=mask, other=0.0)
        c = tl.load(C + d_idx, mask=mask, other=0.0)
        dskip = tl.load(DSKIP + d_idx, mask=mask, other=0.0)

        alpha = tl.exp(DT * a)
        m_next = alpha * m + b * u
        y = c * m_next + dskip * u
        s = 1.0 / (1.0 + tl.exp(-gate))
        out = resid + s * y

        tl.store(OUT + offs, out, mask=mask)
        tl.store(M_NEXT + offs, m_next, mask=mask)


    @triton.jit
    def _resident_ssm_bwd_kernel(
        GRAD_OUT, GRAD_M_NEXT_EXT,
        M, U, A, B, C, DSKIP, GATE,
        DM, DU, DA_ELEM, DB_ELEM, DC_ELEM, DD_ELEM, DGATE, DRESID,
        TOTAL: tl.constexpr,
        D: tl.constexpr,
        DT: tl.constexpr,
        HAS_GRAD_M_NEXT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < TOTAL
        d_idx = offs % D

        go = tl.load(GRAD_OUT + offs, mask=mask, other=0.0)

        m = tl.load(M + offs, mask=mask, other=0.0)
        u = tl.load(U + offs, mask=mask, other=0.0)
        gate = tl.load(GATE + offs, mask=mask, other=0.0)

        a = tl.load(A + d_idx, mask=mask, other=0.0)
        b = tl.load(B + d_idx, mask=mask, other=0.0)
        c = tl.load(C + d_idx, mask=mask, other=0.0)
        dskip = tl.load(DSKIP + d_idx, mask=mask, other=0.0)

        alpha = tl.exp(DT * a)
        m_next = alpha * m + b * u
        y = c * m_next + dskip * u
        s = 1.0 / (1.0 + tl.exp(-gate))

        dresid = go
        dy = go * s
        dgate = go * y * s * (1.0 - s)

        dc_elem = dy * m_next
        dd_elem = dy * u

        dm_next = dy * c

        if HAS_GRAD_M_NEXT:
            gm = tl.load(GRAD_M_NEXT_EXT + offs, mask=mask, other=0.0)
            dm_next += gm

        dm = dm_next * alpha
        da_elem = dm_next * m * DT * alpha
        db_elem = dm_next * u
        du = dy * dskip + dm_next * b

        tl.store(DM + offs, dm, mask=mask)
        tl.store(DU + offs, du, mask=mask)
        tl.store(DA_ELEM + offs, da_elem, mask=mask)
        tl.store(DB_ELEM + offs, db_elem, mask=mask)
        tl.store(DC_ELEM + offs, dc_elem, mask=mask)
        tl.store(DD_ELEM + offs, dd_elem, mask=mask)
        tl.store(DGATE + offs, dgate, mask=mask)
        tl.store(DRESID + offs, dresid, mask=mask)


def triton_resident_ssm_forward(
    M: torch.Tensor,
    U: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    Dskip: torch.Tensor,
    Gate: torch.Tensor,
    Residual: torch.Tensor,
    dt: float,
    block: int = 256,
):
    if not triton_active_for(M):
        raise RuntimeError("Triton CUDA path is not active.")

    M = M.contiguous()
    U = U.contiguous()
    Gate = Gate.contiguous()
    Residual = Residual.contiguous()

    A = A.contiguous()
    B = B.contiguous()
    C = C.contiguous()
    Dskip = Dskip.contiguous()

    N, D = M.shape
    TOTAL = N * D

    OUT = torch.empty_like(M)
    M_NEXT = torch.empty_like(M)

    grid = (triton.cdiv(TOTAL, block),)

    _resident_ssm_fwd_kernel[grid](
        M, U, A, B, C, Dskip, Gate, Residual, OUT, M_NEXT,
        TOTAL=TOTAL,
        D=D,
        DT=float(dt),
        BLOCK=block,
    )

    return OUT, M_NEXT


def triton_resident_ssm_backward(
    grad_out: torch.Tensor,
    grad_m_next_external: Optional[torch.Tensor],
    M: torch.Tensor,
    U: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    Dskip: torch.Tensor,
    Gate: torch.Tensor,
    dt: float,
    block: int = 256,
):
    if not triton_active_for(M):
        raise RuntimeError("Triton CUDA path is not active.")

    grad_out = grad_out.contiguous()
    M = M.contiguous()
    U = U.contiguous()
    Gate = Gate.contiguous()

    A = A.contiguous()
    B = B.contiguous()
    C = C.contiguous()
    Dskip = Dskip.contiguous()

    has_grad_m_next = grad_m_next_external is not None

    if has_grad_m_next:
        grad_m_next_external = grad_m_next_external.contiguous()
    else:
        grad_m_next_external = torch.empty_like(grad_out)

    N, D = M.shape
    TOTAL = N * D

    DM = torch.empty_like(M)
    DU = torch.empty_like(U)
    DA_ELEM = torch.empty_like(M)
    DB_ELEM = torch.empty_like(M)
    DC_ELEM = torch.empty_like(M)
    DD_ELEM = torch.empty_like(M)
    DGATE = torch.empty_like(Gate)
    DRESID = torch.empty_like(grad_out)

    grid = (triton.cdiv(TOTAL, block),)

    _resident_ssm_bwd_kernel[grid](
        grad_out, grad_m_next_external,
        M, U, A, B, C, Dskip, Gate,
        DM, DU, DA_ELEM, DB_ELEM, DC_ELEM, DD_ELEM, DGATE, DRESID,
        TOTAL=TOTAL,
        D=D,
        DT=float(dt),
        HAS_GRAD_M_NEXT=has_grad_m_next,
        BLOCK=block,
    )

    # Robust first version:
    # Elementwise gradients are fused in Triton.
    # Parameter reductions remain PyTorch reductions.
    DA = DA_ELEM.sum(dim=0)
    DB = DB_ELEM.sum(dim=0)
    DC = DC_ELEM.sum(dim=0)
    DD = DD_ELEM.sum(dim=0)

    return DM, DU, DA, DB, DC, DD, DGATE, DRESID


class ResidentSSMAutograd(torch.autograd.Function):
    """
    Custom autograd function for resident SSM primitive.

    This gives us:
        - fused Triton forward on CUDA
        - fused Triton elementwise backward on CUDA
        - PyTorch fallback everywhere else
    """

    @staticmethod
    def forward(ctx, M, U, A, B, C, Dskip, Gate, Residual, dt: float):
        dt_float = float(dt)
        use_triton = triton_active_for(M)

        if use_triton:
            OUT, M_NEXT = triton_resident_ssm_forward(
                M, U, A, B, C, Dskip, Gate, Residual, dt_float
            )
        else:
            OUT, M_NEXT = resident_ssm_forward_reference(
                M, U, A, B, C, Dskip, Gate, Residual, dt_float
            )

        ctx.save_for_backward(M, U, A, B, C, Dskip, Gate)
        ctx.dt = dt_float
        ctx.use_triton = use_triton

        return OUT, M_NEXT

    @staticmethod
    def backward(ctx, grad_out, grad_m_next_external):
        M, U, A, B, C, Dskip, Gate = ctx.saved_tensors
        dt_float = ctx.dt

        if grad_out is None:
            grad_out = torch.zeros_like(M)

        if ctx.use_triton:
            grads = triton_resident_ssm_backward(
                grad_out,
                grad_m_next_external,
                M,
                U,
                A,
                B,
                C,
                Dskip,
                Gate,
                dt_float,
            )
        else:
            grads = resident_ssm_backward_reference(
                grad_out,
                grad_m_next_external,
                M,
                U,
                A,
                B,
                C,
                Dskip,
                Gate,
                dt_float,
            )

        dM, dU, dA, dB, dC, dD, dGate, dResidual = grads

        return dM, dU, dA, dB, dC, dD, dGate, dResidual, None


def resident_ssm_autograd(
    M: torch.Tensor,
    U: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    Dskip: torch.Tensor,
    Gate: torch.Tensor,
    Residual: torch.Tensor,
    dt: float,
):
    return ResidentSSMAutograd.apply(M, U, A, B, C, Dskip, Gate, Residual, dt)
