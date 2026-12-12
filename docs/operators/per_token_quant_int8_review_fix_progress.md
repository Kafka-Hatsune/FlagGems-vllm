# per_token_quant_int8 Review Fix Progress

## Context

- PR: #956 `[Hopper][Metax][PPU][Mthreads][Hygon]: add optimized per_token_quant_int8 Triton operator`
- Source branch: `Kafka-Hatsune:ops/per_token_quant_int8`
- Source commit: `b452f523f67f70536f11afd2e93c658a6e6306b5`
- Fix branch: `fix/per_token_quant_int8-review`
- Reviewer: `Vincent-Xiao`
- Tracking started: 2026-12-07
- Current status: **F4 fixed and validated on PPU**. F1 has a PPU experiment;
  F2/F3 remain pending for the affected platforms.

## Progress Summary

| ID | Review item | Location | Type | Status | Owner | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | Vectorization mechanism comparison with `per_token_group_quant_fp8` | `src/flaggems_vllm/ops/per_token_quant_int8.py:162` | Performance / design | PPU experiment done; cross-platform decision pending | TBD | Benchmark comparison |
| F2 | Hopper autotune search-space size and possible `flagtune` expand use | `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177` | Autotune / maintenance | TODO | TBD | Search-space analysis |
| F3 | Avoid padding cost for non-power-of-two hidden sizes | General PR comment | Performance | PPU prototype evaluated; integration deferred | TBD | Main+Tail benchmark |
| F4 | Explicit INT64 row/stride address calculation | `src/flaggems_vllm/ops/per_token_quant_int8.py:1` | Correctness / overflow safety | Fixed on PPU; MetaX path pending validation | TBD | Large-shape tests |

## Review Items

### F1: Vectorization mechanism

**Reviewer comment**

The current kernel uses `tl.max_contiguous(tl.arange(0, BLOCK_N), VEC_SIZE)`, while the existing
`per_token_group_quant_fp8` operator mainly changes the amount of data processed per CTA through
`NGROUPS`, tile packing, and `num_warps`, relying on the Triton compiler to generate vectorized
loads/stores. These are different mechanisms: contiguity analysis versus tile partitioning.
Because `tl.arange` already carries full contiguity information, the current `VEC_SIZE` may
actually restrict the compiler's contiguity inference.

The reviewer asks for:

- An explanation of the difference between the two vectorization mechanisms.
- Justification for why this operator should use `tl.max_contiguous`.
- A performance comparison if the `per_token_group_quant_fp8` vectorization approach is used.

**Current implementation**

- `src/flaggems_vllm/ops/per_token_quant_int8.py:162`
- Reference implementation to compare against: `src/flaggems_vllm/ops/per_token_group_quant_fp8.py`

**Fix plan**

- [x] Inspect the generated Triton code for different `VEC_SIZE` values and confirm whether
      contiguity inference is being limited.
- [x] Add a short design note comparing the two vectorization strategies.
- [x] Benchmark the current approach against a variant closer to `per_token_group_quant_fp8`.
- [ ] Keep the faster approach, or document why the alternatives are unsuitable.

**PPU result (2026-12-07):** A fixed-config comparison of
`tl.max_contiguous(tl.arange(...), VEC_SIZE)` against plain `tl.arange(...)`
showed only noise-level differences. The deltas were +1.65%, +0.48%, -0.11%,
and -0.20% on `(7, 4096)`, `(2048, 4096)`, `(2048, 13824)`, and
`(4096, 5120)` respectively. The current hint does not measurably restrict PPU
vectorization, but the final decision still needs NVIDIA/MetaX coverage.

**Status:** PPU experiment complete; cross-platform decision pending.

### F2: Hopper autotune search space

**Reviewer comment**

Evaluate the search-space size. If it is particularly large, consider moving it into the
`flagtune` expand space.

**Current implementation**

- `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177`
- The current generated configuration produces approximately 480 + 12 = 492 candidates before
  runtime pruning.

**Fix plan**

- [ ] Measure the effective candidate count after `_prune_quant_configs` for representative shapes.
- [ ] Evaluate tuning time and compile-cache impact.
- [ ] Decide whether to retain the current YAML, reduce the candidate set, or move expansion into
      the `flagtune` expand mechanism.
- [ ] Record the decision and supporting measurements in this document.

**Status:** TODO (Hopper-specific; cannot be validated on the current PPU host).

### F3: Non-power-of-two hidden-size padding

**Reviewer comment**

The kernel uses `next_power_of_2(N)` directly. For example, `N=5120` becomes `BLOCK_N=8192`,
leaving 3072 padding elements, or 37.5% of the logical tile. Masking avoids invalid global-memory
accesses, but padding can still increase layout, reduction, and register-allocation costs.

The existing `scaled_int8_quant.py` contains `_dynamic_int8_quant_kernel_main_tail` and
`_decompose_main_tail()` for non-power-of-two hidden sizes. The reviewer suggests evaluating a
Main+Tail strategy, for example splitting 5120 into 4096 + 1024, computing a shared AbsMax in
registers, and quantizing the Main and Tail tiles separately.

**Current implementation**

- Common launch: `src/flaggems_vllm/ops/per_token_quant_int8.py:243`
- MetaX flat launch: `src/flaggems_vllm/runtime/backend/_metax/ops/per_token_quant_int8.py:186`
- Reference implementation: `src/flaggems_vllm/ops/scaled_int8_quant.py`

**Fix plan**

- [x] Compare the current power-of-two tile with a Main+Tail decomposition on common widths such
      as 5120 and 16384.
- [ ] Reuse `_decompose_main_tail()` where practical, or document why its structure is not a good
      fit for this kernel.
- [x] Verify that the shared AbsMax is computed consistently across Main and Tail tiles.
- [x] Benchmark register usage, reduction cost, and end-to-end latency.

**PPU result (2026-12-07):** A `4096 + 1024` prototype was exact against vLLM
and reached ~1.19x and ~1.32x vLLM speedup on `(1024, 5120)` and `(1024, 5137)`
with 16 warps. Compared with the current autotuned GEMS path, however, the gain
was only ~2.6% on `(4096, 5120)` and ~4.2% on `(1024, 5137)`, while small
workloads such as `(7, 5120)` were slower. The prototype is not adopted globally
without a broader shape sweep and a tuned dispatch threshold.

**Status:** PPU prototype evaluated; global integration deferred.

### F4: INT64 address calculation

**Reviewer comment**

The common kernel's `rows * stride_xm` and `rows * N`, and the MetaX flat kernel's
`row * stride_xm` and `row * N`, do not explicitly use INT64 address offsets. With large token
counts, large hidden sizes, or large strides, INT32 lowering can overflow before pointer addition.

The reviewer suggests following `scaled_int8_quant`'s
`pid.to(tl.int64) * hidden_size` pattern, converting potentially large row and stride offsets to
INT64, or adding explicit input-range constraints and safe dispatch.

**Current implementation**

- Common input offset: `src/flaggems_vllm/ops/per_token_quant_int8.py:165`
- Common partitioned input offset: `src/flaggems_vllm/ops/per_token_quant_int8.py:200`
- Common output offset: `src/flaggems_vllm/ops/per_token_quant_int8.py:208`
- MetaX flat input offset: `src/flaggems_vllm/runtime/backend/_metax/ops/per_token_quant_int8.py:153`
- MetaX flat output offset: `src/flaggems_vllm/runtime/backend/_metax/ops/per_token_quant_int8.py:154`

**Fix plan**

- [x] Convert row offsets and stride-based offsets to `tl.int64` before multiplication.
- [x] Audit every input/output pointer expression in both the common and MetaX paths.
- [ ] Add large-offset tests or document explicit supported limits if full INT64 indexing is not
      feasible on every backend.
- [x] Confirm there is no measurable regression in the normal shape range.

**Implemented changes**

- The common kernel promotes `row_block` to `tl.int64` before computing row offsets.
- Non-unit column strides are promoted to `tl.int64` only in the strided branch.
- The MetaX flat kernel promotes both the row id and non-unit column offsets to
  `tl.int64`.

**PPU result (2026-12-07):** Exact-match checks passed for FP16, BF16, and FP32
across contiguous, strided, and transposed layouts. The PPU quick suite passed
149 tests. The five-shape latency sweep stayed within measurement noise while
remaining 1.02x-1.23x faster than vLLM.

**Status:** Fixed on PPU; MetaX execution still needs validation on MetaX hardware.

## Validation Checklist

- [x] `pytest -q tests/test_per_token_quant_int8.py --quick` (149 passed on PPU)
- [x] PPU latency sweep for the benchmark's default shapes
- [ ] `pytest -q benchmark/test_per_token_quant_int8.py --level core --iter 1 --warmup 1`
- [ ] Run targeted tests on every affected backend, including the MetaX flat kernel path.
- [x] Run `pre-commit` on all changed files.
- [x] Confirm the production path still has no Torch compute fallback.
- [ ] Update the PR review threads after each item is fixed and validated.

## Progress Log

| Date | Action | Result |
| --- | --- | --- |
| 2026-12-07 | Created `fix/per_token_quant_int8-review` from `b452f52` | Done |
| 2026-12-07 | Added this progress-tracking document | Done |
| 2026-12-07 | F1: PPU fixed-config vectorization comparison | Done; cross-platform decision pending |
| 2026-12-07 | F2: autotune search-space evaluation | Pending |
| 2026-12-07 | F3: PPU Main+Tail prototype | Evaluated; integration deferred |
| 2026-12-07 | F4: INT64 address safety | Fixed and PPU-validated |
| 2026-12-07 | PPU quick functional suite | 149 passed |
| 2026-12-07 | `pre-commit` on changed files | Passed |
| 2026-12-07 | No-Torch-fallback static check | 0 violations |

## PPU Validation Notes

- Host: 16x `PPU-ZW810E`, PyTorch 2.10.0, Triton 3.6.0, vendor `thead`.
- The installed `vllm` is `0.24.0+empty` and does not contain
  `vllm._C_stable_libtorch`. Tests were run with a temporary in-process stub for
  that module; no repository code was changed for the workaround.
- Correctness compared quantized values and scales against vLLM with zero
  absolute and relative tolerance.
