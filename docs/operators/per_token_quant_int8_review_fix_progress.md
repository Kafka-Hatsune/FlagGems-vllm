# per_token_quant_int8 Review Fix Progress

## Context

- PR: #956 `[Hopper][Metax][PPU][Mthreads][Hygon]: add optimized per_token_quant_int8 Triton operator`
- Source branch: `Kafka-Hatsune:ops/per_token_quant_int8`
- Source commit: `b452f523f67f70536f11afd2e93c658a6e6306b5`
- Fix branch: `fix/per_token_quant_int8-review`
- Reviewer: `Vincent-Xiao`
- Tracking started: 2026-12-07
- Hopper manual validation guide:
  `docs/operators/per_token_quant_int8_hopper_manual_validation.md`
- Current status: **F4 fixed and validated on PPU and MetaX**. F1 was
  re-evaluated on PPU and MetaX and the contiguity hint retained; F3 Main+Tail
  was evaluated on both platforms but not adopted. F2 remains Hopper-specific,
  and NVIDIA confirmation of the F1 decision is still pending.

## Progress Summary

| ID | Review item | Location | Type | Status | Owner | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | Vectorization mechanism comparison with `per_token_group_quant_fp8` | `src/flaggems_vllm/ops/per_token_quant_int8.py:162` | Performance / design | PPU + MetaX decision: keep hint; NVIDIA confirmation pending | TBD | Benchmark comparison |
| F2 | Hopper autotune search-space size and possible `flagtune` expand use | `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177` | Autotune / maintenance | TODO | TBD | Search-space analysis |
| F3 | Avoid padding cost for non-power-of-two hidden sizes | General PR comment | Performance | PPU + MetaX evaluation complete; not adopted | TBD | Main+Tail benchmark |
| F4 | Explicit INT64 row/stride address calculation | `src/flaggems_vllm/ops/per_token_quant_int8.py:1` | Correctness / overflow safety | Fixed on PPU and MetaX; opt-in regression added | TBD | Large-shape tests (MetaX 2026-12-12) |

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
- [x] Keep the faster approach, or document why the alternatives are unsuitable.

**PPU result (2026-12-12):** The earlier bf16-only comparison was noise-level,
so the sweep was expanded to FP16/BF16/FP32, five representative shapes,
contiguous/strided/transposed layouts, `VEC_SIZE` 8/16, and `num_warps` 4/8.
Removing `tl.max_contiguous` produced repeatable regressions in several fixed
configurations: about 9% for FP32 `(1024, 4096)` with `VEC_SIZE=8,
num_warps=4`, 7% for FP32 `(2048, 13824)`, 5% for FP32 `(4096, 5120)`, and
13% for strided BF16 `(1024, 4096)`. The compiled TTIR/TTGIR/LLVM/HGBIN also
changed, confirming that `VEC_SIZE` affects code generation rather than merely
restating `tl.arange` contiguity.

The PPU result therefore supports keeping the hint: it is not a blanket
restriction on contiguity inference and is beneficial for selected FP32 and
strided schedules. NVIDIA confirmation is still required before treating this
as a fully cross-vendor decision.

**MetaX result (2026-12-12):** The same fixed-configuration sweep was repeated
on MetaX C550 with `VEC_SIZE` 8/16 and `num_warps` 4/8. On common-kernel shapes,
the hint/no-hint ratio stayed within +/-1.5%, i.e. measurement noise. On the
MetaX flat path, contiguous layouts were also neutral to favorable (hint up to
18% faster for selected FP32 shapes and never materially slower), while strided
and transposed layouts were 14%-50% faster with the hint. Correctness matched
vLLM exactly in every timed case. MetaX therefore also supports keeping the
hint rather than removing it or making it backend-specific.

**Status:** PPU + MetaX decision: keep `max_contiguous`; NVIDIA confirmation pending.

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
- [x] Reuse `_decompose_main_tail()` where practical, or document why its structure is not a good
      fit for this kernel.
- [x] Verify that the shared AbsMax is computed consistently across Main and Tail tiles.
- [x] Benchmark register usage, reduction cost, and end-to-end latency.

**PPU result (2026-12-12):** Main+Tail was expanded to all three dtypes,
contiguous/strided/transposed layouts, and NaN/Inf/tie/zero patterns. It matched
vLLM exactly in every correctness case. Performance, however, was
shape-dependent:

- `(4096, 5137)`: 12-16% faster than the current autotuned path for FP16/BF16,
  and about 6% faster for FP32.
- `(4096, 5500)`: roughly 9% faster for FP16/BF16, 3% for FP32.
- `(4096, 6500)`: roughly 6-7% faster for FP16/BF16, 3% for FP32.
- `(4096, 5120)`: only about 3% faster for FP16/BF16 and slightly slower for
  FP32.
- `(4096, 6144)`, `(4096, 7168)`, and `(4096, 8000)`: no consistent win, with
  some dtypes/widths slower.

The N sweep shows that a general dispatch rule cannot be derived from padding
alone: similarly padded widths land on both sides of the crossover. A PPU-only
shape whitelist would overfit the benchmark and is not justified by the current
data. The current autotuned path is therefore retained; Main+Tail remains an
option only if a later workload-specific PPU path is explicitly scoped.

**MetaX result (2026-12-12):** A padded vs Main+Tail sweep was run at `M=4096`
for widths 5137, 5500, 6500, 5120, 6144, 7168, 8000, and 13824 on all three
dtypes. Main+Tail was 10%-23% faster for 5120, 10%-14% faster for 5500, and
2%-9% faster for 6144, but neutral for 5137 and 9%-35% slower for
6500/7168/8000/13824. The crossover is not predictable from padding alone, so
the MetaX data leads to the same conclusion as PPU: do not add a general
Main+Tail path or a benchmark-specific width whitelist.

**Status:** PPU + MetaX evaluation complete; not adopted due to inconsistent gains.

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
- [x] Add large-offset tests or document explicit supported limits if full INT64 indexing is not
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

**MetaX result (2026-12-12):** The flat kernel and the common path matched the
vLLM reference with zero tolerance on 153 shape/dtype/layout combinations
(FP16/BF16/FP32 x contiguous/strided/transposed), and the host dispatch picked
the expected kernel for every case. A `140000 x 16384` FP16 input (2.29e9
elements, row offsets past INT32) confirmed the INT64 promotion: GEMS stayed
finite and matched a per-row float32 reference, while the vLLM reference
produced non-finite scales from row 131072 on. Below that row both paths agreed
exactly, so zero-tolerance parity with vLLM holds up to 2**31 elements and the
reference itself overflows beyond it.

The stress case is now preserved as an opt-in regression,
`test_per_token_quant_int8_large_offsets`. It uses the same `140000 x 16384`
allocation for the flat input/output paths and a `70M` row-stride view with
`M=32` for the common input path. It is skipped by default because it allocates
more than 4 GiB; enable it with
`FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1`.

**Status:** Fixed on PPU and MetaX; MetaX regression test added (2026-12-12).

## Validation Checklist

- [x] `pytest -q tests/test_per_token_quant_int8.py --quick` (149 passed on PPU; 149 passed and 1 opt-in test skipped on MetaX)
- [x] `pytest -q tests/test_per_token_quant_int8.py` (320 passed and 1 opt-in test skipped on MetaX)
- [x] `FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1 pytest -q tests/test_per_token_quant_int8.py::test_per_token_quant_int8_large_offsets` (MetaX, 2026-12-12)
- [x] PPU latency sweep for the benchmark's default shapes
- [x] F1: PPU expanded vectorization sweep across FP16/BF16/FP32, layouts,
      `VEC_SIZE`, and `num_warps`, plus generated-code comparison. Decision:
      keep `tl.max_contiguous`.
- [x] F1: MetaX common/flat vectorization sweep. Decision: keep
      `tl.max_contiguous`.
- [x] F3: PPU Main+Tail correctness suite and hidden-size sweep
      (`5120`-`8000`). Decision: do not adopt because gains are inconsistent.
- [x] F3: MetaX Main+Tail performance sweep (`4096` x `5120`-`13824`).
      Decision: do not adopt because gains are inconsistent.
- [x] `pytest -q benchmark/test_per_token_quant_int8.py --level core --iter 1 --warmup 1` (MetaX, 2026-12-12)
- [ ] Run targeted tests on every affected backend, including the MetaX flat kernel path. (MetaX done 2026-12-12; other backends pending)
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
| 2026-12-12 | F1: expanded PPU vectorization sweep and compiled-code comparison | Keep `tl.max_contiguous`; cross-platform confirmation pending |
| 2026-12-12 | F3: expanded PPU Main+Tail correctness and hidden-size sweep | Exact correctness; gains inconsistent, so not adopted |
| 2026-12-12 | MetaX environment via `COMPILER=keep bash tools/setup.sh --no-venv metax` | vendor `metax` confirmed |
| 2026-12-12 | MetaX flat + common zero-tolerance sweep vs vLLM (153 cases) | 153/153 exact |
| 2026-12-12 | MetaX INT64 stress (`140000 x 16384`, offsets past INT32) | GEMS exact; vLLM reference overflows from row 131072 |
| 2026-12-12 | MetaX quick suite | 148 passed, 1 environment-limited failure |
| 2026-12-12 | MetaX core benchmark and flat-shape sweep | 0.97x-1.43x vs vLLM |
| 2026-12-12 | `pre-commit` on changed files (MetaX host) | Passed |
| 2026-12-12 | No-Torch-fallback static check (common + `_metax`) | 0 violations |
| 2026-12-12 | F1: MetaX common + flat vectorization sweep | Keep hint; common neutral, flat strided/transposed 14%-50% faster |
| 2026-12-12 | F3: MetaX Main+Tail sweep (`M=4096`, widths 5120-13824) | Mixed 10%-23% wins and 9%-35% losses; not adopted |
| 2026-12-12 | F4: opt-in large-offset regression test | Added and passed on MetaX |
| 2026-12-12 | MetaX invalid-input mismatch | Test now follows vLLM behavior; quick suite 149 passed, 1 skipped |
| 2026-12-12 | MetaX core benchmark rerun (`--iter 20 --warmup 10`) | 0.985x-1.27x vs vLLM; one-iteration FP16 outlier did not reproduce |

## PPU Validation Notes

- Host: 16x `PPU-ZW810E`, PyTorch 2.10.0, Triton 3.6.0, vendor `thead`.
- The installed `vllm` is `0.24.0+empty` and does not contain
  `vllm._C_stable_libtorch`. Tests were run with a temporary in-process stub for
  that module; no repository code was changed for the workaround.
- Correctness compared quantized values and scales against vLLM with zero
  absolute and relative tolerance.

## MetaX Validation Notes

- Host: 8x `MetaX C550`, MACA 3.8.2.6, driver 3.8.1, PyTorch 2.10.0+metax3.8.2.2,
  Triton 3.6.0, vLLM 0.28.0 (`vllm_metax`), `flag-gems` 5.4.0, vendor `metax`.
- The 2026-12-12 F1/F3/F4 follow-up rerun used the current workspace
  environment: PyTorch 2.10.0+metax3.8.1.0, Triton 3.6.0 (FlagTree), vLLM
  0.24.0 with the `fl` plugin, vendor `metax`.
- Environment prepared with `COMPILER=keep bash tools/setup.sh --no-venv metax`,
  which keeps the image's Triton instead of installing the profile's
  `flagtree` pin.
- Correctness compared quantized values and scales against vLLM with zero
  absolute and relative tolerance, on the MetaX flat kernel path
  (`M >= 64` and `5120 <= N <= 16384`) and on the common path.
- Benchmark (`--level core --iter 1 --warmup 1`): 0.97x-1.43x vs vLLM on the
  core shapes and 0.98x-1.43x on an extra flat-shape set. Single-iteration
  timings, so treat small deltas as noise.
- The follow-up core rerun (`--iter 20 --warmup 10`) measured 0.985x-1.27x vs
  vLLM. A one-iteration FP16 `(7, 4096)` result of 0.54x did not reproduce with
  more iterations and is treated as noise.
- `test_per_token_quant_int8_invalid_input[nonviewable]` is environment
  dependent: the MetaX PyTorch build replaces an incompatible `.view()` with
  `.contiguous().view()` instead of raising `RuntimeError`, and the vLLM
  reference does not raise either. The test now compares GEMS against the vLLM
  reference behavior (exception type or successful output) instead of assuming
  official PyTorch view semantics.
- The opt-in large-offset regression passed on MetaX with
  `FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1`.
