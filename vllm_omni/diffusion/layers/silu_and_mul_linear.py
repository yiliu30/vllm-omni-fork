# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``RowParallelLinear(silu_and_mul(gate_up))`` with SwiGLU fused into the linear's activation quantizer."""

from __future__ import annotations

import torch
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import RowParallelLinear


def row_parallel_silu_and_mul(linear: torch.nn.Module, gate_up: torch.Tensor) -> torch.Tensor | None:
    """Output of ``linear(silu_and_mul(gate_up))[0]`` via the quant method's fused path, or ``None``.

    Only quant methods exposing ``apply_silu_and_mul`` (the XPU MXFP4/MXFP8 online methods)
    take this path. It mirrors ``RowParallelLinear.forward`` (rank-0 bias, TP all-reduce) and
    declines LoRA-wrapped or hooked layers, whose ``forward`` must still run.
    """
    if (
        type(linear) is not RowParallelLinear
        or isinstance(linear, BaseLayerWithLoRA)
        or not linear.input_is_parallel
        or linear._forward_pre_hooks
        or linear._forward_hooks
        or getattr(linear, "_hook_registry", None) is not None
    ):
        return None
    apply_silu_and_mul = getattr(linear.quant_method, "apply_silu_and_mul", None)
    if apply_silu_and_mul is None:
        return None
    bias = None if (linear.tp_rank > 0 or linear.skip_bias_add) else linear.bias
    out = apply_silu_and_mul(linear, gate_up, bias)
    if out is None:
        return None
    if linear.reduce_results and linear.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    return out
