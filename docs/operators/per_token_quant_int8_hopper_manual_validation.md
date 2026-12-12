# per_token_quant_int8 Hopper Manual Validation Guide

This guide is for validating the remaining Hopper-specific review items without
Codex. It assumes the operator already passes on PPU and MetaX. The goal is to
close F1 and F2 on Hopper, record enough evidence for the PR review, and avoid
leaving temporary experimental code in the branch.

## Remaining scope

| Item | What still needs Hopper evidence | Required output |
| --- | --- | --- |
| F1 | Does `tl.max_contiguous(..., VEC_SIZE)` help or hurt on Hopper? | Hint/no-hint latency table and a keep/remove decision |
| F2 | Is the Hopper autotune search space too large? | Raw/pruned candidate counts, cold/warm tuning time, cache size, decision |
| Regression | Do functional tests and the core benchmark pass on Hopper? | Test and benchmark summary |

F3 (Main+Tail) was evaluated on PPU and MetaX and is not adopted. It does not
need another implementation pass on Hopper unless the core benchmark shows a
specific padding regression that is not covered by the existing evidence.

## 1. Prepare the branch

Clone or enter the repository, then fetch the review branch from the fork:

```bash
git remote -v
git fetch <FORK_REMOTE> fix/per_token_quant_int8-review
git switch -c fix/per_token_quant_int8-review --track \
  <FORK_REMOTE>/fix/per_token_quant_int8-review
git pull --ff-only
```

Install the NVIDIA test environment:

```bash
pip install -U "setuptools>=64,<82" wheel packaging
pip install --no-build-isolation -e '.[test,test-nvidia]'
```

Record the host and software versions:

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version \
  --format=csv
PYTHONPATH=src python - <<'PY'
import torch
import triton
import vllm
import flaggems_vllm

print("torch", torch.__version__)
print("triton", triton.__version__)
print("vllm", vllm.__version__)
print("package", flaggems_vllm.__file__)
print("vendor", flaggems_vllm.runtime.device.vendor_name)
print("gpu", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("sms", torch.cuda.get_device_properties(0).multi_processor_count)
PY
```

On Hopper, `vendor_name` should be `nvidia` and compute capability should be
`(9, 0)`. Confirm that the loaded tuned config comes from the Hopper YAML:

```bash
PYTHONPATH=src python - <<'PY'
from flaggems_vllm.ops.per_token_quant_int8 import _get_quant_configs

configs = _get_quant_configs()
print("candidate configs:", len(configs))
print("first config:", configs[0])
PY
```

The current Hopper YAML expands to 480 configs in the first generator and
another 12 in the second generator, for 492 raw candidates before pruning.
If this is not 492, stop and check that the active backend is really `_nvidia`
and the architecture is `hopper`.

## 2. Functional baseline

Run these before performance experiments. Do not benchmark on a cache produced
by a different source revision.

```bash
PYTHONPATH=src python -m pytest -q tests/test_per_token_quant_int8.py --quick
PYTHONPATH=src python -m pytest -q tests/test_per_token_quant_int8.py
```

Expected on an unchanged branch: the quick suite passes and the full suite
passes with the large-offset test skipped by default.

Optionally validate the INT64 large-offset path on Hopper:

```bash
FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1 \
  PYTHONPATH=src python -m pytest -q \
  tests/test_per_token_quant_int8.py::test_per_token_quant_int8_large_offsets
```

This allocates more than 4 GiB. Run it only when the GPU has enough free memory.

## 3. F1: vectorization mechanism on Hopper

### 3.1 Measure the current hint version

Use a clean tuning/compile cache for a reproducible cold-cache comparison:

```bash
unset FLAGGEMS_DB_URL
export FLAGGEMS_CACHE_DIR=$(mktemp -d)
export TRITON_CACHE_DIR=$(mktemp -d)

PYTHONPATH=src python -m pytest -q \
  benchmark/test_per_token_quant_int8.py \
  --level core --iter 20 --warmup 10 -s \
  | tee /tmp/per_token_quant_int8_hopper_hint.txt
```

Keep the complete output and the benchmark result JSON if the benchmark is
configured to write one.

### 3.2 Measure the no-hint variant

Back up the operator, apply a temporary patch, and rerun the same benchmark
with new caches. Do not commit this temporary patch.

```bash
cp src/flaggems_vllm/ops/per_token_quant_int8.py \
  /tmp/per_token_quant_int8.py.hint.bak

python - <<'PY'
from pathlib import Path

path = Path("src/flaggems_vllm/ops/per_token_quant_int8.py")
text = path.read_text()

old_main = "cols = tl.max_contiguous(tl.arange(0, BLOCK_N), VEC_SIZE)"
new_main = "cols = tl.arange(0, BLOCK_N)"
assert text.count(old_main) == 1
text = text.replace(old_main, new_main)

old_parts = """cols = tl.program_id(1) * (BLOCK_N // QUANT_PARTS) + tl.max_contiguous(
                tl.arange(0, BLOCK_N // QUANT_PARTS), VEC_SIZE
            )"""
new_parts = """cols = tl.program_id(1) * (BLOCK_N // QUANT_PARTS) + tl.arange(
                0, BLOCK_N // QUANT_PARTS
            )"""
assert text.count(old_parts) == 1
text = text.replace(old_parts, new_parts)
path.write_text(text)
PY

export FLAGGEMS_CACHE_DIR=$(mktemp -d)
export TRITON_CACHE_DIR=$(mktemp -d)

PYTHONPATH=src python -m pytest -q \
  benchmark/test_per_token_quant_int8.py \
  --level core --iter 20 --warmup 10 -s \
  | tee /tmp/per_token_quant_int8_hopper_no_hint.txt

cp /tmp/per_token_quant_int8.py.hint.bak \
  src/flaggems_vllm/ops/per_token_quant_int8.py
git diff --exit-code -- src/flaggems_vllm/ops/per_token_quant_int8.py
```

### 3.3 Record and decide

For each dtype/shape, record both latencies. Compute:

```text
latency_ratio = no_hint_latency / hint_latency
```

- `latency_ratio > 1.03`: the hint is better on that case.
- `latency_ratio < 0.97`: removing the hint is better on that case.
- Otherwise: treat it as noise.

| dtype | shape | hint latency (ms) | no-hint latency (ms) | ratio | note |
| --- | --- | --- | --- | --- | --- |
| BF16 | (7, 512) | | | | |
| BF16 | (7, 4096) | | | | |
| BF16 | (83, 512) | | | | |
| BF16 | (2048, 4096) | | | | |
| BF16 | (2048, 13824) | | | | |
| FP16 | ... | | | | |
| FP32 | ... | | | | |

Decision rule:

- Keep `tl.max_contiguous` unless the no-hint variant is at least 5% faster on
  most core shapes and is not materially slower on any core shape.
- If Hopper shows a large, repeatable no-hint win, do not remove the hint
  globally: PPU and MetaX data support keeping it. Instead propose a
  Hopper-specific schedule or a tuning parameter and document the trade-off.
- If results are mixed or within noise, keep the hint. This is the current
  PPU/MetaX decision and the lowest-risk outcome.

## 4. F2: Hopper autotune search space

### 4.1 Count raw and pruned candidates

Run this after a normal import on the Hopper host:

```bash
PYTHONPATH=src python - <<'PY'
import torch
import triton

from flaggems_vllm.ops.per_token_quant_int8 import (
    _get_quant_configs,
    _prune_quant_configs,
)

configs = _get_quant_configs()
shapes = [
    (7, 512),
    (7, 4096),
    (83, 512),
    (2048, 4096),
    (2048, 13824),
    (1, 128),
    (128, 4097),
    (4096, 8192),
]
dtypes = [torch.float16, torch.bfloat16, torch.float32]

print("raw", len(configs))
print("dtype,M,N,stride_xn,BLOCK_N,raw,pruned")
for dtype in dtypes:
    dummy = torch.empty(0, dtype=dtype, device="cuda")
    for M, N in shapes:
        for stride_xn in (1, 2):
            named_args = {
                "M": M,
                "N": N,
                "BLOCK_N": triton.next_power_of_2(N),
                "x_ptr": dummy,
                "stride_xm": N * stride_xn,
                "stride_xn": stride_xn,
            }
            pruned = _prune_quant_configs(configs, named_args)
            print(
                str(dtype).split(".")[-1],
                M,
                N,
                stride_xn,
                named_args["BLOCK_N"],
                len(configs),
                len(pruned),
                sep=",",
            )
PY
```

Save the output as CSV. The important number is the pruned count, not the raw
492 candidates, because `_prune_quant_configs` removes most invalid schedules
for each shape/dtype/layout.

### 4.2 Measure cold and warm tuning cost

Run each representative shape in a fresh process with a fresh cache. The timer
starts after imports and input allocation, so it measures the first-call tuning
and compilation path rather than Python startup.

```bash
measure_shape() {
  local M=$1
  local N=$2
  local DTYPE=$3
  local CACHE_DIR=$(mktemp -d)

  FLAGGEMS_CACHE_DIR="$CACHE_DIR" \
  TRITON_CACHE_DIR="$CACHE_DIR/triton" \
  PYTHONPATH=src python - "$M" "$N" "$DTYPE" <<'PY'
import sys
import time

import torch
import flaggems_vllm

M, N, dtype_name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
dtype = getattr(torch, dtype_name)
x = torch.rand((M, N), dtype=dtype, device="cuda")
torch.cuda.synchronize()

start = time.perf_counter()
flaggems_vllm.per_token_quant_int8(x)
torch.cuda.synchronize()
print(f"cold_seconds={time.perf_counter() - start:.3f}")
PY

  echo "cache_files=$(find "$CACHE_DIR" -type f | wc -l)"
  echo "cache_size=$(du -sh "$CACHE_DIR" | cut -f1)"
}

unset FLAGGEMS_DB_URL
measure_shape 7 512 float16
measure_shape 7 4096 float16
measure_shape 83 512 float16
measure_shape 2048 4096 float16
measure_shape 2048 13824 float16
```

Repeat with `bfloat16` and `float32` if the first pass shows the cache is large.
To measure a warm hit, rerun the same shape in a new process with the same
`FLAGGEMS_CACHE_DIR` and `TRITON_CACHE_DIR`.

### 4.3 Decision matrix

Use the following as engineering guidance, not as a new repository hard gate:

- Keep the current YAML if cold first-call tuning is acceptable for each core
  shape, warm cache hits are fast, and the pruned candidate count is small
  enough that the cache does not grow without bound.
- Reduce the YAML first if a few parameters dominate the candidate count but
  are never selected for core shapes. Remove obviously invalid combinations or
  use the existing pruning rules more aggressively.
- Move expansion into `flagtune` only if measurements show that the current
  YAML is both large and expensive, and the team needs a much larger search
  space. This is a code change, not just a YAML edit: `per_token_quant_int8`
  is not currently registered in `runtime.common.OP_KEY_ORDERS` /
  `DEFAULT_STRATEGIES` or in `ConfigLoader._build_expand_registry`, so an
  expand path requires a separate design and review.

Record the final decision in the progress document. If the outcome is "keep",
the measured numbers are the evidence; no operator code change is required.

## 5. Core benchmark and regression checks

Run the production benchmark once more after restoring the hint version:

```bash
PYTHONPATH=src python -m pytest -q \
  benchmark/test_per_token_quant_int8.py \
  --level core --iter 20 --warmup 10 -s
```

Run the static checks:

```bash
python tools/ci_checks/check_no_torch_fallback.py \
  src/flaggems_vllm/ops/per_token_quant_int8.py

pre-commit run --all-files
```

If `pre-commit` is unavailable, run the equivalent hooks directly:

```bash
black --check tests/test_per_token_quant_int8.py
isort --profile black --check-only tests/test_per_token_quant_int8.py
flake8 tests/test_per_token_quant_int8.py
```

## 6. Update the progress document

Edit `docs/operators/per_token_quant_int8_review_fix_progress.md`:

1. Add a `Hopper result` paragraph under F1 with the latency table summary and
   the keep/remove decision.
2. Add a `Hopper result` paragraph under F2 with raw/pruned counts, cold/warm
   tuning time, cache size, and the keep/reduce/expand decision.
3. Update the F1/F2 status cells and the current-status summary.
4. Add the Hopper rows to the Validation Checklist and Progress Log.
5. If F2 says "keep", explicitly state that no code change is required.

Use this template:

```markdown
**Hopper result (YYYY-MM-DD):** F1 hint/no-hint comparison:
"<summary>". Decision: keep `tl.max_contiguous` / remove on Hopper only.

F2 raw candidates: 492. Pruned candidates and cold-cache tuning:
"<table or summary>". Cache size: "<size>". Decision: keep current YAML /
reduce candidates / move to flagtune expand.
```

Commit and push only after the temporary no-hint patch has been reverted:

```bash
git status --short
git diff --check
git add docs/operators/per_token_quant_int8_review_fix_progress.md \
  docs/operators/per_token_quant_int8_hopper_manual_validation.md
git commit -m "docs(per_token_quant_int8): record Hopper validation"
git push <FORK_REMOTE> fix/per_token_quant_int8-review
```

## Final checklist

- [ ] Hopper hardware/software versions recorded.
- [ ] Quick and full functional tests recorded.
- [ ] Optional large-offset test recorded if memory allows.
- [ ] F1 hint/no-hint benchmark recorded and temporary patch reverted.
- [ ] F2 raw/pruned candidate counts and tuning time recorded.
- [ ] F2 decision recorded as keep, reduce, or expand.
- [ ] Core benchmark recorded.
- [ ] No-Torch-fallback check passed.
- [ ] Progress document updated.
- [ ] Branch pushed to the review fork.
