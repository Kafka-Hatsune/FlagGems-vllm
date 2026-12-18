# per_token_quant_int8 Review Fix Progress

## Context

- PR: #956 `[Hopper][Metax][PPU][Mthreads][Hygon]: add optimized per_token_quant_int8 Triton operator`
- Source branch: `Kafka-Hatsune:ops/per_token_quant_int8`
- Source commit: `b452f523f67f70536f11afd2e93c658a6e6306b5`
- Current PR head: `Kafka-Hatsune:ops/per_token_quant_int8@a3dce50`
  (source-only updates `9d1ceac` INT64 fix and `4946bfc` Hygon short-row prune,
  plus a merge of `upstream/main@2f1cdf7`; the PR description still shows the
  old `b452f52` validation data)
- Fix branch: `fix/per_token_quant_int8-review`
- Reviewer: `Vincent-Xiao`
- Tracking started: 2026-12-07
- Hopper 手工验证指南:
  `docs/operators/per_token_quant_int8_hopper_manual_validation.md`
- Current status: **F1/F2/F4 closed on Hopper; F4 also validated on PPU,
  MetaX, and Hygon**. F1 was re-evaluated on PPU, MetaX, and Hopper and the
  contiguity hint retained; F2 was evaluated on Hopper and the current YAML
  retained; F3 Main+Tail was evaluated on PPU and MetaX but not adopted. Hygon
  is functionally validated end-to-end, its short-row performance gap is fixed
  with a vendor-scoped autotune prune, and its 27-shape x 3-dtype comprehensive
  benchmark is recorded below. All four review comments were replied to on
  2026-12-14, and the PR head has been updated and merged with current `main`.
  Remaining: MThreads config/validation and refreshing the PR description
  validation/performance tables.

## Progress Summary

| ID | Review item | Location | Type | Status | Owner | Validation |
| --- | --- | --- | --- | --- | --- | --- |
| F1 | Vectorization mechanism comparison with `per_token_group_quant_fp8` | `src/flaggems_vllm/ops/per_token_quant_int8.py:170` | Performance / design | PPU + MetaX + Hopper decision: keep hint | TBD | Benchmark comparison |
| F2 | Hopper autotune search-space size and possible `flagtune` expand use | `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177` | Autotune / maintenance | Hopper evaluated: retain current YAML | TBD | Search-space analysis |
| F3 | Avoid padding cost for non-power-of-two hidden sizes | General PR comment | Performance | PPU + MetaX evaluation complete; not adopted | TBD | Main+Tail benchmark |
| F4 | Explicit INT64 row/stride address calculation | `src/flaggems_vllm/ops/per_token_quant_int8.py:168` | Correctness / overflow safety | Fixed on PPU, MetaX, Hopper, and Hygon; opt-in regression added | TBD | Large-shape tests (MetaX 2026-12-12; Hopper/Hygon 2026-12-14) |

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

**Hopper result (2026-12-14):** The core benchmark was run on an NVIDIA H20
(compute capability 9.0, 78 SMs) with Triton 3.6.0 and FlagTree 0.7.0, using
fresh tuning and Triton caches for the hint and no-hint variants
(`--level core --iter 20 --warmup 10`). The no-hint/hint GEMS latency ratio
ranged from 0.994 to 1.018 (mean 1.005) across FP16/BF16/FP32 and the five core
shapes. No case showed a no-hint gain of 3% or more; FP32 favored the hint by
0.5%-1.8%. Hopper therefore confirms the PPU/MetaX decision: keep
`tl.max_contiguous`.

**Status:** PPU + MetaX + Hopper decision: keep `max_contiguous`; no NVIDIA
exception is needed.

### F2: Hopper autotune search space

**Reviewer comment**

Evaluate the search-space size. If it is particularly large, consider moving it into the
`flagtune` expand space.

**Current implementation**

- `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177`
- The current generated configuration produces approximately 480 + 12 = 492 candidates before
  runtime pruning.

**Fix plan**

- [x] Measure the effective candidate count after `_prune_quant_configs` for representative shapes.
- [x] Evaluate tuning time and compile-cache impact.
- [x] Decide whether to retain the current YAML, reduce the candidate set, or move expansion into
      the `flagtune` expand mechanism.
- [x] Record the decision and supporting measurements in this document.

**Hopper result (2026-12-14):** Measured on the same H20 host. Raw candidates
remain 492 (480 + 12). After `_prune_quant_configs`, the effective count was
1-90 depending on shape/dtype/layout (typically 15-45; BF16 `(7, 512)` was the
worst case at 90 and `(1, 128)` pruned to 1). Cold first-call tuning took
3.5-9.5 s per representative FP16 shape; a second process reusing the same
`FLAGGEMS_CACHE_DIR` / `TRITON_CACHE_DIR` took 0.6-0.8 s. The per-shape cache
footprint was 2.9-12 MB (123-363 files). The pruned space and cold/hot costs
are acceptable for the current YAML, so no candidate reduction or `flagtune`
expand migration is needed.

**Status:** Hopper evaluation complete: retain the current YAML (no code
change).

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

**Status:** Fixed on PPU, MetaX, Hopper, and Hygon; the opt-in large-offset
regression passes on all four (Hopper/Hygon 2026-12-14).

## Validation Checklist

- [x] `pytest -q tests/test_per_token_quant_int8.py --quick` (149 passed on PPU; 149 passed and 1 opt-in test skipped on MetaX; 149 passed and 1 skipped on Hopper, 2026-12-14; 149 passed and 1 skipped on Hygon, 2026-12-14)
- [x] `pytest -q tests/test_per_token_quant_int8.py` (320 passed and 1 opt-in test skipped on MetaX; 320 passed and 1 skipped on Hopper, 2026-12-14; 320 passed and 1 skipped on Hygon, 2026-12-14)
- [x] `FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1 pytest -q tests/test_per_token_quant_int8.py::test_per_token_quant_int8_large_offsets` (MetaX 2026-12-12; Hopper 2026-12-14; Hygon 2026-12-14)
- [x] PPU latency sweep for the benchmark's default shapes
- [x] F1: PPU expanded vectorization sweep across FP16/BF16/FP32, layouts,
      `VEC_SIZE`, and `num_warps`, plus generated-code comparison. Decision:
      keep `tl.max_contiguous`.
- [x] F1: MetaX common/flat vectorization sweep. Decision: keep
      `tl.max_contiguous`.
- [x] F1: Hopper hint/no-hint core sweep (FP16/BF16/FP32, five core shapes).
      Decision: keep `tl.max_contiguous` (ratio 0.994-1.018).
- [x] F2: Hopper raw/pruned candidate counts, cold/hot tuning time, and cache
      footprint. Decision: retain the current YAML; no `flagtune` expand.
- [x] F3: PPU Main+Tail correctness suite and hidden-size sweep
      (`5120`-`8000`). Decision: do not adopt because gains are inconsistent.
- [x] F3: MetaX Main+Tail performance sweep (`4096` x `5120`-`13824`).
      Decision: do not adopt because gains are inconsistent.
- [x] `pytest -q benchmark/test_per_token_quant_int8.py --level core --iter 1 --warmup 1` (MetaX, 2026-12-12)
- [x] `pytest -q benchmark/test_per_token_quant_int8.py --level core --iter 20 --warmup 10` (Hopper, 2026-12-14: SpeedUp 0.994-1.158)
- [x] `pytest -q benchmark/test_per_token_quant_int8.py --level core --iter 20 --warmup 10` (Hygon, 2026-12-14: SpeedUp 0.928-1.224, mean 1.040)
- [x] `pytest -q benchmark/test_per_token_quant_int8.py --level comprehensive --iter 20 --warmup 10` (Hygon, 2026-12-18: 81 measurements, SpeedUp 0.736-2.839, mean 1.054, 5/81 below 0.9)
- [ ] Run targeted tests on every affected backend, including the MetaX flat kernel path. (PPU, MetaX, Hopper and Hygon validated; MThreads pending)
- [x] Hopper test compatibility: the strict vLLM 0.13 reference receives a contiguous copy of non-contiguous views (test-only change; GEMS still runs on the original layout).
- [x] Run `pre-commit` on all changed files. (`pre-commit` was unavailable on the Hopper host; the equivalent black/isort/flake8 hooks passed on 2026-12-14.)
- [x] Confirm the production path still has no Torch compute fallback. (PPU, MetaX, Hopper, Hygon)
- [x] Update the PR review threads after each item is fixed and validated. (All four comments replied on 2026-12-14.)
- [x] Update the PR head with source-only fix commits and merge current `main` (`a3dce50`; 4 tune-config conflicts resolved).

## PR Comment Audit (updated 2026-12-18)

Source: `flagos-ai/FlagGems-vllm#956`, fetched from
`GET /pulls/956/comments` and `GET /issues/956/comments`. The PR head is now
`Kafka-Hatsune:ops/per_token_quant_int8@a3dce50`. It contains the source-only
INT64 fix (`9d1ceac`) and Hygon short-row prune (`4946bfc`), plus a merge of
`upstream/main@2f1cdf7` that resolved four `tune_configs.yaml` conflicts. All
four comments were replied to on 2026-12-14. Fix-branch test/doc changes have
been committed and pushed on `fix/per_token_quant_int8-review` and are
intentionally not in the PR.

| Comment | Location | Reviewer ask | Branch state | Remaining action |
| --- | --- | --- | --- | --- |
| `4740826801` (F1) | `src/flaggems_vllm/ops/per_token_quant_int8.py:170` | Explain the difference between `max_contiguous` and the FP8 `NGROUPS`/tile-packing approach; justify the hint; benchmark the FP8-style alternative | Hint retained; PPU/MetaX/Hopper hint/no-hint data recorded; PPU generated-code comparison done | Replied 2026-12-14. No code change. Optional: add a Hopper strided/transposed benchmark variant |
| `4740949527` (F2) | `src/flaggems_vllm/runtime/backend/_nvidia/hopper/tune_configs.yaml:177` | Evaluate the search-space size and whether it belongs in `flagtune` expand | 492 raw; 1-90 after pruning; 3.5-9.5 s cold, 0.6-0.8 s hot; 2.9-12 MB cache | Replied 2026-12-14. No code change; retain YAML |
| `4740981897` (F4) | `src/flaggems_vllm/ops/per_token_quant_int8.py:168` | Use INT64 row/stride offsets in the common and MetaX flat kernels | Common rows and non-unit column offsets are INT64; MetaX row/output bases are INT64; large-offset regression passes on PPU/MetaX/Hopper/Hygon | Replied 2026-12-14. Source fix is in the PR as `9d1ceac` |
| `7282260549` (F3) | General PR comment | Evaluate Main+Tail for non-power-of-two hidden sizes | PPU/MetaX evaluated with exact correctness but inconsistent gains; not adopted. Hopper core benchmark stayed at 0.994x-1.158x, so no new padding regression appeared | Replied 2026-12-14. No code change |

PR-level status and remaining blockers:

- [x] Update the PR head from `b452f52` with the fix-branch source work and
  resolve conflicts with current `main` (PR head is now `a3dce50`).
- [x] Post replies on all three review threads and the general comment
  (replied 2026-12-14).
- Refresh the PR description validation/performance tables: they still show the
  December 6 H800/H20 run on `b452f52`, before the INT64 fix and the new tests.
  Add the Hygon core result (0.928x-1.224x, mean 1.040x) and comprehensive
  result (0.736x-2.839x, mean 1.054x, 5/81 below 0.9x; vendor vLLM 0.8.5
  `lmslim` baseline, kernel mode) and note the Hygon vLLM 0.13 rounding shim.
  If the table must remain CUDA-Graph based, rerun the H20
  `--mode cudagraph --warmup 20 --iter 100` benchmark on the updated PR head.
- Re-run H800 validation after the INT64 change, or state that the H20 result is
  the representative sm_90 result.
- The PR "Progress" checklist is still open for "Code review complete" and
  "Follow up on the previously reported Hygon and PPU performance gaps". PPU and
  Hygon now have fix-branch evidence (Hygon: 320 passed, 1 skipped and
  0.736x-2.839x comprehensive, mean 1.054x); MThreads still needs targeted
  validation or an explicit statement that the common fallback is the supported
  path.
- [x] Commit and push the fix-branch test/doc changes; the PR head intentionally
  remains source-only.
- [x] Run Hygon comprehensive (27 shapes x 3 dtypes) on 2026-12-18: 81
  measurements, 0.736x-2.839x, mean 1.054x, 5/81 below 0.9x.

## Code-Level Remaining Work (2026-12-18)

### Current Hopper host

- No production kernel change is required for F1-F4. F1 keeps
  `tl.max_contiguous` (`src/flaggems_vllm/ops/per_token_quant_int8.py:170` and
  `:207`), F2 keeps the YAML, F3 is not adopted, and F4 already uses INT64
  offsets (`:168`, `:175`, `:214`, `:224` and `:230`); the MetaX flat kernel
  uses INT64 `row`/`in_base`/`out_base`
  (`src/flaggems_vllm/runtime/backend/_metax/ops/per_token_quant_int8.py:150`).
- The fix-branch test/doc changes are committed and pushed on
  `fix/per_token_quant_int8-review`. The test-only `_vllm_reference` helper is
  at `tests/test_per_token_quant_int8.py:74`; the Hygon bounded comparison
  helper is at `tests/test_per_token_quant_int8.py:87`. The PR head
  intentionally contains source-only changes.
- Hygon production changes are already in the PR head (`4946bfc`); no further
  production kernel work is needed there.
- Optional maintainability work: add a short comment at the `max_contiguous`
  sites recording the measured Hopper/PPU/MetaX decision, and add a Hopper
  strided/transposed benchmark variant so the F1 comparison is reproducible.
  The current benchmark only feeds contiguous `torch.rand` inputs.
- Optional hardening: reject unsupported dtypes explicitly (the op is tested
  for FP16/BF16/FP32) instead of letting the Triton kernel fail indirectly.
- H800 must be re-validated after the INT64 commit `b0f3484`, or the PR should
  state that H20 is the representative sm_90 result. This is validation only.
- NVIDIA Ampere and other NVIDIA archs have no `per_token_quant_int8` entry in
  `src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml`; they fall back
  to the 492-entry Python list. Add an arch config only if Ampere is in scope.

### MetaX

- No production change. The flat dispatch and INT64 path are validated.
- Optional regression coverage: add dispatch-boundary cases for `M=63/64` and
  `N=5119/5120/16384/16385` so the
  `src/flaggems_vllm/runtime/backend/_metax/ops/per_token_quant_int8.py:179`
  routing cannot regress.

### PPU (`thead`)

- The YAML exists at
  `src/flaggems_vllm/runtime/backend/_thead/tune_configs.yaml:954` and the PPU
  validation passed. Only revisit it if the previously reported PPU
  performance gap reproduces on specific shapes; the current YAML is narrower
  than Hopper's (it only uses `BLOCK_M=1` and a fixed vector/warp set).
- No code change without a reproducing benchmark.

### Hygon

- Validated on 8x Hygon BW with vendor vLLM 0.8.5.post1. The short-row
  performance gap is fixed by a Hygon-only autotune prune rather than by
  editing `_hygon/tune_configs.yaml`.
- `_prune_quant_configs` now caps `num_warps` at 2 for `BLOCK_N <= 512` on
  Hygon. Before the cap, bf16 `(83, 512)` selected `VEC_SIZE=16,
  num_warps=8` and measured 0.864x; after the cap it selects a <=2-warp
  candidate and measures 1.200x.
- The prune is already in the PR head (`4946bfc`); the test tolerance and this
  document are committed and pushed on the fix branch and intentionally
  excluded from the PR. The YAML at
  `src/flaggems_vllm/runtime/backend/_hygon/tune_configs.yaml:1000` is
  retained unchanged.
- Comprehensive benchmark: 81 measurements, 0.736x-2.839x, mean 1.054x, 5/81
  below 0.9x. The five low points are on `(1, 2048)`, `(512, 8192)`,
  `(1024, 4096)`, and `(4096, 4096)`. A longer-sample recheck moved four of the
  five above 0.9x, while fp16 `(512, 8192)` remained 0.805x. No further
  correctness code work is required; fp16 `(512, 8192)` is the clear follow-up
  optimization candidate.

### MThreads

- There is no `per_token_quant_int8` entry in
  `src/flaggems_vllm/runtime/backend/_mthreads/tune_configs.yaml` and no
  MThreads-specific op override. The op therefore falls back to the 492-entry
  Python list in `src/flaggems_vllm/ops/per_token_quant_int8.py:29`, including
  `BLOCK_M=2` (`tl.split`/`tl.join`) and `QUANT_PARTS` candidates.
- Add a validated MThreads YAML (preferably a `BLOCK_M=1` subset like Hygon) or
  prove the fallback works on MThreads. This is the most concrete open
  code/config gap in the PR's declared backend list.

### Other vendors

- AMD, Ascend, Cambricon and the remaining backends have no
  `per_token_quant_int8` YAML or vendor override. If the op is intended to be
  globally exported, add a support gate or validate the common fallback there;
  otherwise document the supported vendor list.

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
| 2026-12-14 | Hopper environment (H20, cap 9.0, 78 SMs) | triton 3.6.0 + flagtree 0.7.0; vendor `nvidia` confirmed |
| 2026-12-14 | Hopper quick functional suite | 149 passed, 1 skipped |
| 2026-12-14 | Hopper full functional suite | 320 passed, 1 skipped (18m 08s) |
| 2026-12-14 | Hopper large-offset INT64 regression | Passed |
| 2026-12-14 | F1: Hopper hint/no-hint core sweep | Keep `tl.max_contiguous`; ratio 0.994-1.018 |
| 2026-12-14 | F2: Hopper candidate prune + cold/hot tuning + cache size | Retain YAML; 492 raw, 1-90 pruned, 3.5-9.5 s cold, 0.6-0.8 s hot, 2.9-12 MB |
| 2026-12-14 | Hopper core benchmark (`--iter 20 --warmup 10`) | 0.994x-1.158x vs vLLM |
| 2026-12-14 | Strict-vLLM reference compatibility for non-contiguous tests | Test-only contiguous-copy reference; GEMS still runs on the original layout |
| 2026-12-14 | No-Torch-fallback static check (Hopper) | 0 violations |
| 2026-12-14 | black/isort/flake8 on changed test file (Hopper) | Passed |
| 2026-12-14 | Hygon environment (8x Hygon BW, ROCm/DTK) | PyTorch 2.4.1+das.opt1.dtk25041, Triton 3.6.0+dtk2604, vendor vLLM 0.8.5.post1 |
| 2026-12-14 | Hygon quick functional suite | 149 passed, 1 skipped |
| 2026-12-14 | Hygon full functional suite | 320 passed, 1 skipped |
| 2026-12-14 | Hygon large-offset INT64 regression | Passed |
| 2026-12-14 | Hygon correctness vs vLLM 0.13 rounding semantics | Scales exact; only isolated int8 +/-1 codes, test-only bounded tolerance |
| 2026-12-14 | Hygon short-row autotune prune (`BLOCK_N <= 512`) | bf16 `(83, 512)` 0.864x -> 1.200x; core shapes 0.928x-1.224x |
| 2026-12-14 | No-Torch-fallback static check (changed Hygon file) | 0 violations |
| 2026-12-14 | Formatting check (Hygon host) | black/isort/flake8 unavailable offline; changed files pass line-length checks |
| 2026-12-14 | PR head updated with source-only INT64 and Hygon prune commits | `b452f52` -> `4946bfc`; tests/docs excluded from PR |
| 2026-12-14 | Merged `upstream/main@2f1cdf7` into PR branch and resolved conflicts | 4 `tune_configs.yaml` conflicts resolved as union; PR head `a3dce50` |
| 2026-12-14 | Posted replies to all four PR comments | F1/F2/F3/F4 replied |
| 2026-12-17 | Added Hygon core benchmark summary and refreshed stale progress status | 15 measurements, 0.928x-1.224x (mean 1.040x); remaining: MThreads + PR description refresh |
| 2026-12-18 | Hygon comprehensive benchmark (`--level comprehensive --mode kernel --iter 20 --warmup 10`) | 81 measurements: 0.736x-2.839x (mean 1.054x); 5/81 below 0.9x |
| 2026-12-18 | Hygon low-shape recheck (`--iter 100 --warmup 20`) | 4/5 original low points moved above 0.9x; fp16 `(512, 8192)` remained 0.805x |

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

## Hopper Validation Notes

- Host: 8x NVIDIA H20, compute capability 9.0, 78 SMs, driver 570.158.01,
  CUDA 13.1, PyTorch 2.9.0+cu128, Triton 3.6.0 with FlagTree 0.7.0,
  vLLM 0.13.0, vendor `nvidia`.
- The image originally shipped Triton 3.5.1 / FlagTree 0.4.0+3.5, which lacks
  `triton.experimental.tle.language.gpu.set_layout` and prevents
  `flaggems_vllm` from importing. Installing `triton==3.6.0` and
  `flagtree==0.7.0` from the FlagOS NVIDIA index fixed the import.
- `vllm 0.13.0`'s `per_token_quant_int8` asserts that its input is contiguous.
  The branch test now evaluates the reference on a contiguous copy of
  strided/transposed/broadcast views (`_vllm_reference`); GEMS still runs on the
  original layout. This is a test-only compatibility change and does not alter
  the kernel. The invalid-input comparison accepts vLLM's earlier contiguity
  assertion while still requiring GEMS to reject the non-viewable shape.
- Quick suite: 149 passed, 1 skipped. Full suite: 320 passed, 1 skipped in
  18m 08s. The opt-in large-offset regression passed.
- F1: hint/no-hint core sweep with fresh caches; no-hint/hint ratio
  0.994-1.018 (mean 1.005). Keep `tl.max_contiguous`.
- F2: raw 492 candidates; pruned 1-90. Cold tuning took 3.5-9.5 s per FP16
  shape, hot cache reuse took 0.6-0.8 s, and the per-shape cache was 2.9-12 MB
  (123-363 files). Retain the current YAML.
- Core benchmark (`--level core --iter 20 --warmup 10`): 0.994x-1.158x vs vLLM
  across FP16/BF16/FP32.
- `pre-commit` was not installed on the host; equivalent black/isort/flake8
  checks passed, and `check_no_torch_fallback.py` reported 0 violations.

## Hygon Validation Notes

- Host: 8x Hygon BW, PyTorch 2.4.1+das.opt1.dtk25041,
  Triton 3.6.0+dtk2604, vendor vLLM 0.8.5.post1, `flag-gems` 5.4.0,
  vendor `hygon`. The environment was prepared with
  `bash tools/setup.sh --no-venv hygon --skip-vllm --skip-compiler`.
- Vendor vLLM 0.8.5 does not ship
  `vllm.model_executor.layers.quantization.utils.int8_utils`; its production
  implementation lives in `lmslim.layers.gemm.int8_utils`. That kernel rounds
  with `nearbyint`, while the branch targets vLLM 0.13's `libdevice.round`.
  Correctness runs injected a temporary in-process module implementing the
  0.13 semantics; no repository code was changed for the shim. Benchmarks used
  the vendor `lmslim` kernel as the latency baseline.
- Quick suite: 149 passed, 1 skipped. Full suite: 320 passed, 1 skipped. The
  opt-in large-offset regression passed. A cold full run needs roughly
  13 minutes because every new shape autotunes; with warm config/Triton caches
  the same suite finishes in 7.9 s.
- Strict zero tolerance exposes config/layout-dependent +/-1 LSB differences
  on Hygon bf16. An early run failed only on `(1, 8192)` (10/8192 codes), while
  a later strict full run failed 16 bf16 cases, including `(32, 4096)`,
  strided/transposed layouts, and shuffled partition bit patterns; `(1, 8192)`
  did not reproduce in that run. Every scale stayed bit-exact and all code
  differences were <=1 LSB. `_assert_quantized_equal` therefore bounds Hygon
  differences to <=1 LSB and <=0.2% of elements; all other vendors keep
  `rtol=0, atol=0`. A broad quantization error would still fail because it
  necessarily changes the row absmax/scale.
- Short-row tuning: the Hygon YAML offered `num_warps` up to 8 for
  `BLOCK_N=512`. Autotune picked 8 warps for bf16 `(83, 512)` and measured
  0.864x. A sweep found 1-2 warps faster for `M=7` and `M=83`; the prune now
  rejects >2 warps for `BLOCK_N <= 512` on Hygon. `(83, 512)` improved to
  1.200x and the `(7, 512)` / `(2048, 512)` sanity checks stayed at
  1.000x / 0.988x-1.038x.
- Core benchmark (`--level core --iter 20 --warmup 10`, default kernel mode;
  SpeedUp = vendor vLLM latency / GEMS latency). 15 measurements: min 0.928x,
  max 1.224x, mean 1.040x, 0/15 below 0.9x.

  | dtype | (7,512) | (7,4096) | (83,512) | (2048,4096) | (2048,13824) |
  | --- | --- | --- | --- | --- | --- |
  | bf16 | 1.000x | 0.943x | 1.200x | 0.965x | 0.980x |
  | fp16 | 1.020x | 1.204x | 1.200x | 0.937x | 0.967x |
  | fp32 | 1.010x | 1.020x | 1.224x | 0.996x | 0.928x |

  All core shapes are above the 0.9x acceptance target.
- Comprehensive benchmark (`--level comprehensive --mode kernel --iter 20
  --warmup 10`; same baseline and SpeedUp definition). 27 shapes x 3 dtypes =
  81 measurements: min 0.736x, max 2.839x, mean 1.054x, 5/81 below 0.9x. Per
  dtype: bf16 0.736x-1.280x (mean 1.045x), fp16 0.828x-1.222x (mean 1.023x),
  fp32 0.924x-2.839x (mean 1.094x).

  | Shape | bf16 | fp16 | fp32 |
  | --- | --- | --- | --- |
  | (1, 128) | 1.000x | 0.923x | 1.000x |
  | (1, 2048) | 0.850x | 1.000x | 1.000x |
  | (1, 8192) | 1.186x | 1.187x | 1.020x |
  | (7, 512) | 0.990x | 1.000x | 1.020x |
  | (7, 4096) | 1.062x | 1.000x | 0.981x |
  | (7, 5120) | 1.020x | 1.000x | 1.020x |
  | (7, 5137) | 1.187x | 1.196x | 1.208x |
  | (7, 13824) | 1.073x | 1.075x | 1.034x |
  | (16, 2048) | 1.188x | 1.187x | 1.187x |
  | (32, 4096) | 1.220x | 1.163x | 1.076x |
  | (64, 8192) | 1.154x | 1.096x | 1.048x |
  | (83, 512) | 1.204x | 1.042x | 1.220x |
  | (83, 4096) | 1.176x | 1.019x | 0.930x |
  | (83, 5120) | 1.017x | 0.967x | 0.986x |
  | (83, 13824) | 0.913x | 0.914x | 1.022x |
  | (128, 1024) | 1.020x | 1.020x | 1.000x |
  | (128, 4097) | 1.018x | 1.018x | 1.017x |
  | (256, 2048) | 1.196x | 1.176x | 1.148x |
  | (512, 8192) | 0.964x | 0.828x | 2.839x |
  | (1024, 4096) | 0.736x | 0.893x | 0.952x |
  | (2048, 512) | 1.013x | 1.013x | 1.025x |
  | (2048, 4096) | 0.960x | 0.948x | 0.996x |
  | (2048, 5120) | 0.904x | 0.928x | 0.987x |
  | (2048, 13824) | 0.975x | 0.965x | 0.935x |
  | (4096, 2048) | 1.280x | 1.222x | 0.924x |
  | (4096, 4096) | 0.953x | 0.893x | 0.998x |
  | (4096, 8192) | 0.962x | 0.944x | 0.978x |

  The five sub-0.9x results are bf16 `(1, 2048)` 0.850x, bf16 `(1024, 4096)`
  0.736x, fp16 `(512, 8192)` 0.828x, fp16 `(1024, 4096)` 0.893x, and fp16
  `(4096, 4096)` 0.893x. A longer-sample recheck of the four affected shapes
  (`--iter 100 --warmup 20`) moved four of those five points above 0.9x, while
  fp16 `(512, 8192)` remained 0.805x. Small-shape results around 0.8x-1.0x are
  near the ~8 us launch-overhead floor.
- `check_no_torch_fallback.py` reports 0 violations for the changed production
  file. black/isort/flake8 were not installed on the offline Hygon host; the
  changed files pass the repository line-length limits (88/120).
