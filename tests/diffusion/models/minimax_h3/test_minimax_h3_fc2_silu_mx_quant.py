# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MLP hands silu_and_mul to fc2's quant method only when it exposes a fused path, else runs the ops."""

import pytest
import torch
from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

import vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks as blocks_mod
from vllm_omni.diffusion.layers.silu_and_mul_linear import row_parallel_silu_and_mul
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP
from vllm_omni.quantization.xpu_silu_mul_mx_quant import fused_silu_mul_mx_quant

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FusedMethod:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def apply_silu_and_mul(self, layer, gate_up, bias=None):
        self.calls.append((gate_up, bias))
        return self.result


def _row_parallel(quant_method) -> RowParallelLinear:
    linear = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(linear)
    linear.quant_method = quant_method
    linear.input_is_parallel = True
    linear.tp_rank, linear.tp_size = 0, 1
    linear.skip_bias_add = False
    linear.reduce_results = True
    linear.bias = None
    return linear


def test_fused_quant_method_output_is_returned() -> None:
    out = torch.ones(2, 8)
    method = _FusedMethod(out)
    assert row_parallel_silu_and_mul(_row_parallel(method), torch.zeros(2, 64)) is out
    assert len(method.calls) == 1


@pytest.mark.parametrize("method", [UnquantizedLinearMethod(), _FusedMethod(None)])
def test_declines_without_a_fused_path(method) -> None:
    assert row_parallel_silu_and_mul(_row_parallel(method), torch.zeros(2, 64)) is None


def test_declines_a_hooked_linear() -> None:
    method = _FusedMethod(torch.ones(2, 8))
    linear = _row_parallel(method)
    linear.register_forward_pre_hook(lambda module, args: None)
    assert row_parallel_silu_and_mul(linear, torch.zeros(2, 64)) is None
    assert not method.calls


def test_mlp_skips_act_and_fc2_when_fused(monkeypatch: pytest.MonkeyPatch) -> None:
    fused = torch.full((2, 8), 3.0)
    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = lambda x: (torch.zeros(2, 64), None)
    mlp.fc2 = lambda x: pytest.fail("fc2.forward must not run on the fused path")
    mlp.act_fn = lambda x: pytest.fail("act_fn must not run on the fused path")
    monkeypatch.setattr(mlp, "_fuse_fc1_swiglu", lambda x: False)
    monkeypatch.setattr(blocks_mod, "row_parallel_silu_and_mul", lambda linear, gate_up: fused)
    assert mlp(torch.zeros(2, 16)) is fused


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_fused_quant_declines_non_xpu_tensors(fmt: str) -> None:
    assert fused_silu_mul_mx_quant(torch.zeros(4, 128, dtype=torch.bfloat16), fmt) is None
