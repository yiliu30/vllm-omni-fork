# Shared block-sparse attention on XPU

This page covers the XPU executor for the shared block selection introduced by
[PR #8335](https://github.com/vllm-project/vllm-omni/pull/8335) and tracked by
[issue #10604](https://github.com/vllm-project/vllm-omni/issues/10604). The
selector, budgets and protected-prefix policy are the shared ones; XPU supplies
an executor only.

## Configuration

Pin the XPU provider explicitly. The kernel is `block_sparse_sdpa` from
`auto-round-lib >= 0.17.0`, exposed through the `TORCH_SDPA` provider on XPU.

```json
{
  "name": "block_sparse",
  "config": {
    "block_size": [256, 64],
    "selection": {"name": "block_topk", "config": {"target_sparsity": 0.5}},
    "backend": {"require": "TORCH_SDPA", "implementation": "auto"}
  }
}
```

`FLASH_ATTN` exposes the FA4 adapter, which rejects non-CUDA platforms
explicitly. Pinning a provider without a usable adapter fails during resolution;
there is no fallback.
The matching example is
[recipes/attention/minimax-h3-xpu-block-sparse.json](../../../recipes/attention/minimax-h3-xpu-block-sparse.json).
The 256Q geometry changes selection granularity and still needs a quality gate;
use `(64, 64)` for the native per-64Q geometry.

## Execution contract

The adapter consumes `BlockSelection` unchanged:

- `indices`: `[B, Hq, ceil(Sq / Bq), capacity]` int32, each active prefix
  sorted and unique.
- `counts`: `[B, Hq, ceil(Sq / Bq)]` int32.

Selection stays model-side. The adapter converts the compact selection into the
kernel's gap-encoded lookup table on device:

1. Mask entries at or past `counts` (trailing storage is unspecified).
2. The gap of an active entry is its block ID minus the previous active block ID
   (zero for the first entry), which is exactly the run-length LUT the kernel
   reads.
3. The dense LUT is `[B, Hq, Qblocks, Kblocks]` int32 and `counts` is passed as
   `valid_block_num`.

The dense LUT is built from the compact selection, not by re-deriving a block
map, so no host synchronization or sort is needed. The conversion and kernel
launch are wrapped in a `torch.library.custom_op` named
`vllm_omni::xpu_block_sparse_selected_attention` so `torch.compile` sees an
opaque call; the fake implementation only returns the output shape.

## Geometry

| `block_size` | Kernel mode | Requirement |
| --- | --- | --- |
| `(256, 64)` | Native 256Q x 64K (`q_tile_override=256`, `sparse_q_block_tokens=256`) | `head_dim=128` |
| `(64, 64)` | 64Q rows; 256Q multirow when the installed kernel supports it | `head_dim` 64 or 128 |

Native 256Q is the faster mode on B70 but changes selection granularity: one
selection is shared by four 64Q subrows. A `(64, 64)` selection must not be
silently mapped onto the 256Q kernel, and the adapter rejects any other block
geometry. Inputs use BSHD, which maps to the kernel's `NHD` layout without a
transpose; Q/K/V are made contiguous at the op boundary.

Partial heads and sequence tails are bounded by `Sq`/`Skv`; the adapter does not
pad, expand or retile blocks. Causal masks, attention masks and multi-document
packing remain rejected by the shared router.

## Validation status

Measured on Intel Arc Pro B70 with `auto-round-lib` 0.17.0, BF16:

| Check | Result |
| --- | --- |
| Adapter vs selected-block FP32 reference (XPU test, aligned and unaligned Q/K tails) | passes the shipped `atol=0.008`, `rtol=0.02` tolerance |
| Selector, 10,354 tokens | 6.44 ms (4 warps) -> 1.26 ms (32 warps), 5.1x |
| Selector, 32,760 tokens | 44.62 ms (4 warps) -> 4.99 ms (32 warps), 8.9x |
| Op-level attention, S=70,000, 56 Q / 14 KV heads, adapter plus selector, 64Q | dense 1124 ms -> 1081 ms (1.04x) |
| Op-level attention, S=70,000, 56 Q / 14 KV heads, adapter plus selector, native 256Q | dense 1123 ms -> 697 ms (1.61x) |

`benchmarks/diffusion/xpu_block_sparse_attention.py` times the dense baseline,
the shipped adapter path (including the compact-selection to LUT conversion and
the custom-op boundary), and the selector separately. The numbers above use
the real scattered top-k selection, not a contiguous synthetic block map.

Native 256Q is the performance mode on B70. The 64Q path preserves the native
per-64Q selection geometry, but its kernel is the bottleneck at 70k tokens with
real scattered selections (1046 ms adapter vs 2.4 ms LUT conversion), so it is
roughly tied with dense attention on this shape. Warp tuning produces identical
selections and removes the selector as a bottleneck.

End-to-end MiniMax-H3 t2va was run as a functional check on one B70 and on four
B70s at the default recipe. Those runs produced playable video with AAC audio
(`768x416`, 107 frames, 4.458 s video track / 4.459 s container for the small request), but they did not capture
peak device memory or a stage-attribution table. This change therefore makes no
end-to-end latency claim; the performance claim above is op-level attention.

The 1344x768 workload needs about 70k tokens; a single 32 GiB device cannot
hold it and the recipe-scale run used the four-rank strict-Ulysses profile.
That run also required a local relaxation of the layer-offload with strict
Ulysses restriction that this branch keeps out of scope.

Model-level quality gates (Cosmos3 / MiniMax-H3) are still required before this
path is production-ready, especially for the 256Q selection granularity.
