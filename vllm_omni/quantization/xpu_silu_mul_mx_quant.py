# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SwiGLU fused into the MX activation quantizer of an XPU MXFP4/MXFP8 linear.

vLLM's XPU MX linear kernels quantize their BF16 input with a standalone
per-token-group op before the GEMM. When that input is ``silu(gate) * up``,
vllm-xpu-kernels (vllm-project/vllm-xpu-kernels#704) can quantize straight from
the ``[M, 2N]`` gate/up tensor, so the ``[M, N]`` BF16 activation is never
written and re-read. Callers fall back to the unfused path whenever
:func:`fused_silu_mul_mx_quant` returns ``None``.
"""

from __future__ import annotations

import torch
from torch.library import Library
from vllm.utils.torch_utils import direct_register_custom_op

MX_BLOCK_SIZE = 32
_EPS = 1e-10
_MXFP4_OP = "silu_and_mul_per_token_group_quant_mxfp4"
_MXFP8_OP = "silu_and_mul_per_block_quant"


def _has_c_op(name: str) -> bool:
    try:
        return hasattr(torch.ops._C, name)
    except (AttributeError, RuntimeError):
        return False


def _silu_mul_mxfp4_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape[0], x.shape[1] // 2
    x_q = torch.empty((m, n // 2), dtype=torch.uint8, device=x.device)
    x_s = torch.empty((m, n // MX_BLOCK_SIZE), dtype=torch.float32, device=x.device)
    getattr(torch.ops._C, _MXFP4_OP)(x, x_q, x_s, MX_BLOCK_SIZE, _EPS)
    return x_q, x_s


def _silu_mul_mxfp4_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape[0], x.shape[1] // 2
    return (
        x.new_empty((m, n // 2), dtype=torch.uint8),
        x.new_empty((m, n // MX_BLOCK_SIZE), dtype=torch.float32),
    )


def _silu_mul_mxfp8_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape[0], x.shape[1] // 2
    x_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=x.device)
    x_s = torch.empty((m, n // MX_BLOCK_SIZE), dtype=torch.float32, device=x.device)
    # group_size=32 with scale_ue8m0 selects the kernel's MX (power-of-two scale) path.
    getattr(torch.ops._C, _MXFP8_OP)(x_q, x, x_s, MX_BLOCK_SIZE, None, False, True)
    return x_q, x_s


def _silu_mul_mxfp8_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape[0], x.shape[1] // 2
    return (
        x.new_empty((m, n), dtype=torch.float8_e4m3fn),
        x.new_empty((m, n // MX_BLOCK_SIZE), dtype=torch.float32),
    )


_OP_LIB = Library("vllm_omni", "FRAGMENT")
if not hasattr(torch.ops.vllm_omni, "xpu_silu_mul_mxfp4_quant"):
    direct_register_custom_op(
        op_name="xpu_silu_mul_mxfp4_quant",
        op_func=_silu_mul_mxfp4_quant_impl,
        fake_impl=_silu_mul_mxfp4_quant_fake,
        mutates_args=[],
        target_lib=_OP_LIB,
    )
if not hasattr(torch.ops.vllm_omni, "xpu_silu_mul_mxfp8_quant"):
    direct_register_custom_op(
        op_name="xpu_silu_mul_mxfp8_quant",
        op_func=_silu_mul_mxfp8_quant_impl,
        fake_impl=_silu_mul_mxfp8_quant_fake,
        mutates_args=[],
        target_lib=_OP_LIB,
    )


def fused_silu_mul_mx_quant(gate_up: torch.Tensor, fmt: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize ``silu(gate) * up`` of a 2-D ``[M, 2N]`` XPU tensor to ``fmt`` ("mxfp4"/"mxfp8").

    Returns the packed activation and its ``float8_e8m0fnu`` ``[M, N // 32]`` scales in the
    layout vLLM's ``XPUMxFp4LinearKernel``/``XPUMxFp8LinearKernel`` feed their GEMM, or
    ``None`` when the input or the installed vllm-xpu-kernels build cannot take the fused op.
    """
    op_name = {"mxfp4": _MXFP4_OP, "mxfp8": _MXFP8_OP}[fmt]
    if (
        gate_up.device.type != "xpu"
        or gate_up.dim() != 2
        or gate_up.dtype not in (torch.bfloat16, torch.float16)
        or gate_up.shape[-1] % (2 * MX_BLOCK_SIZE) != 0
        or not _has_c_op(op_name)
    ):
        return None
    gate_up = gate_up.contiguous()
    if fmt == "mxfp4":
        x_q, x_s = torch.ops.vllm_omni.xpu_silu_mul_mxfp4_quant(gate_up)
        x_q = x_q.view(torch.float4_e2m1fn_x2)
    else:
        x_q, x_s = torch.ops.vllm_omni.xpu_silu_mul_mxfp8_quant(gate_up)
    return x_q, x_s.to(torch.float8_e8m0fnu)
