# per_token_quant_int8 Hopper 手工验证指南

本文档用于在没有 Codex 的 Hopper 环境中完成剩余验证。前置条件是当前算子已经
在 PPU 和 MetaX 上通过。目标是在 Hopper 上关闭 F1 和 F2，为 PR review 留下
足够证据，并确保分支中不残留临时实验代码。

## 剩余范围

| 项目 | Hopper 上还需要补的证据 | 需要产出的结果 |
| --- | --- | --- |
| F1 | `tl.max_contiguous(..., VEC_SIZE)` 在 Hopper 上是有收益还是回退？ | hint/no-hint 延迟表以及保留/移除结论 |
| F2 | Hopper autotune 搜索空间是否过大？ | 原始/裁剪后候选数、冷热调优时间、缓存大小和结论 |
| 回归 | 功能测试和 core benchmark 是否在 Hopper 上通过？ | 测试和 benchmark 结果摘要 |

F3（Main+Tail）已经在 PPU 和 MetaX 上评估，结论是不采纳。除非 Hopper core
benchmark 暴露出当前证据未覆盖的特定 padding 回退，否则不需要再做实现。

## 1. 准备分支

克隆或进入仓库后，从 fork 拉取 review 分支：

```bash
git remote -v
git fetch <FORK_REMOTE> fix/per_token_quant_int8-review
git switch -c fix/per_token_quant_int8-review --track \
  <FORK_REMOTE>/fix/per_token_quant_int8-review
git pull --ff-only
```

安装 NVIDIA 测试环境：

```bash
pip install -U "setuptools>=64,<82" wheel packaging
pip install --no-build-isolation -e '.[test,test-nvidia]'
```

记录硬件和软件版本：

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

在 Hopper 上，`vendor_name` 应为 `nvidia`，compute capability 应为 `(9, 0)`。
确认加载到的是 Hopper YAML 中的调优配置：

```bash
PYTHONPATH=src python - <<'PY'
from flaggems_vllm.ops.per_token_quant_int8 import _get_quant_configs

configs = _get_quant_configs()
print("candidate configs:", len(configs))
print("first config:", configs[0])
PY
```

当前 Hopper YAML 的第一个生成器展开 480 个配置，第二个生成器再展开 12 个，
裁剪前共 492 个候选。如果这里不是 492，请先停止验证，检查当前后端是否确实是
`_nvidia`、架构是否确实是 `hopper`。

## 2. 功能基线

性能实验前先跑功能测试。不要使用由其他源码版本产生的缓存做 benchmark。

```bash
PYTHONPATH=src python -m pytest -q tests/test_per_token_quant_int8.py --quick
PYTHONPATH=src python -m pytest -q tests/test_per_token_quant_int8.py
```

未修改分支的预期结果：quick suite 通过；完整 suite 通过，大偏移测试默认跳过。

可选：在 Hopper 上验证 INT64 大偏移路径：

```bash
FLAGGEMS_VLLM_RUN_LARGE_OFFSET_TESTS=1 \
  PYTHONPATH=src python -m pytest -q \
  tests/test_per_token_quant_int8.py::test_per_token_quant_int8_large_offsets
```

该测试会分配超过 4 GiB 显存，只在 GPU 空闲显存足够时运行。

## 3. F1：Hopper 上的向量化机制

### 3.1 测量当前保留 hint 的版本

使用干净的调优/编译缓存，保证冷缓存结果可复现：

```bash
unset FLAGGEMS_DB_URL
export FLAGGEMS_CACHE_DIR=$(mktemp -d)
export TRITON_CACHE_DIR=$(mktemp -d)

PYTHONPATH=src python -m pytest -q \
  benchmark/test_per_token_quant_int8.py \
  --level core --iter 20 --warmup 10 -s \
  | tee /tmp/per_token_quant_int8_hopper_hint.txt
```

保存完整输出；如果 benchmark 会写 result JSON，也一并保存。

### 3.2 测量移除 hint 的版本

先备份算子文件，应用临时 patch，然后用新的缓存重跑相同 benchmark。这个 patch
只用于实验，不能提交。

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

### 3.3 记录数据并判定

对每个 dtype/shape 记录两种版本的延迟，计算：

```text
latency_ratio = no_hint_latency / hint_latency
```

- `latency_ratio > 1.03`：该 case 上保留 hint 更好。
- `latency_ratio < 0.97`：该 case 上移除 hint 更好。
- 其他情况：视为噪声。

| dtype | shape | hint 延迟 (ms) | no-hint 延迟 (ms) | 比值 | 备注 |
| --- | --- | --- | --- | --- | --- |
| BF16 | (7, 512) | | | | |
| BF16 | (7, 4096) | | | | |
| BF16 | (83, 512) | | | | |
| BF16 | (2048, 4096) | | | | |
| BF16 | (2048, 13824) | | | | |
| FP16 | ... | | | | |
| FP32 | ... | | | | |

判定规则：

- 除非 no-hint 版本在大多数 core shape 上至少快 5%，且在任何 core shape 上
  都没有明显回退，否则保留 `tl.max_contiguous`。
- 如果 Hopper 上确实出现稳定且明显的 no-hint 收益，不要全局移除 hint：PPU
  和 MetaX 数据都支持保留它。应改为提出 Hopper 专用调度或调优参数，并记录
  权衡。
- 如果结果混杂或都在噪声范围内，保留 hint。这与当前 PPU/MetaX 结论一致，
  也是风险最低的结果。

## 4. F2：Hopper autotune 搜索空间

### 4.1 统计原始和裁剪后的候选数

在 Hopper 主机上正常 import 后运行：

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

把输出保存为 CSV。重点看裁剪后的数量，而不是原始的 492 个候选，因为
`_prune_quant_configs` 会针对每个 shape/dtype/layout 去掉大部分无效调度。

### 4.2 测量冷缓存和热缓存调优成本

每个代表性 shape 使用新进程和新缓存运行。计时从 import 和输入分配之后开始，
因此测量的是首次调优和编译路径，而不是 Python 启动时间。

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

如果第一轮发现缓存很大，再对 `bfloat16` 和 `float32` 重复测量。要测热命中，
用相同的 `FLAGGEMS_CACHE_DIR` 和 `TRITON_CACHE_DIR` 在新进程中重跑同一 shape。

### 4.3 判定矩阵

以下内容是工程建议，不是新增的仓库硬 gate：

- 如果每个 core shape 的首次冷调优时间可接受、热缓存命中很快，且裁剪后的候选
  数不会让缓存无限增长，保留当前 YAML。
- 如果少数参数占据大部分候选数、但从未在 core shape 上被选中，优先精简 YAML。
  删除明显无效的组合，或更积极地使用现有裁剪规则。
- 只有测量表明当前 YAML 既大又慢，并且团队确实需要大得多的搜索空间时，才把
  展开逻辑迁到 `flagtune`。这是代码改动，不只是改 YAML：当前
  `per_token_quant_int8` 没有注册到 `runtime.common.OP_KEY_ORDERS` /
  `DEFAULT_STRATEGIES`，也没有注册到 `ConfigLoader._build_expand_registry`，
  因此 expand 路径需要单独设计和 review。

把最终结论写回进度文档。如果结论是“保留”，测量数据就是证据，不需要改算子代码。

## 5. Core benchmark 和回归检查

恢复 hint 版本后，再跑一次正式 benchmark：

```bash
PYTHONPATH=src python -m pytest -q \
  benchmark/test_per_token_quant_int8.py \
  --level core --iter 20 --warmup 10 -s
```

运行静态检查：

```bash
python tools/ci_checks/check_no_torch_fallback.py \
  src/flaggems_vllm/ops/per_token_quant_int8.py

pre-commit run --all-files
```

如果 `pre-commit` 不可用，直接运行等价 hook：

```bash
black --check tests/test_per_token_quant_int8.py
isort --profile black --check-only tests/test_per_token_quant_int8.py
flake8 tests/test_per_token_quant_int8.py
```

## 6. 更新进度文档

编辑 `docs/operators/per_token_quant_int8_review_fix_progress.md`：

1. 在 F1 下增加 `Hopper result` 段落，包含延迟表摘要和保留/移除结论。
2. 在 F2 下增加 `Hopper result` 段落，包含原始/裁剪候选数、冷热调优时间、
   缓存大小，以及保留/精简/expand 结论。
3. 更新 F1/F2 状态单元格和当前状态摘要。
4. 在 Validation Checklist 和 Progress Log 中增加 Hopper 行。
5. 如果 F2 结论是“保留”，明确写明不需要改代码。

使用以下模板：

```markdown
**Hopper result (YYYY-MM-DD):** F1 hint/no-hint 对照结果：
"<摘要>"。结论：保留 `tl.max_contiguous` / 仅在 Hopper 上移除。

F2 原始候选数：492。裁剪后候选数和冷缓存调优结果：
"<表格或摘要>"。缓存大小："<大小>"。结论：保留当前 YAML /
精简候选 / 迁移到 flagtune expand。
```

确认临时 no-hint patch 已回滚后再提交和推送：

```bash
git status --short
git diff --check
git add docs/operators/per_token_quant_int8_review_fix_progress.md \
  docs/operators/per_token_quant_int8_hopper_manual_validation.md
git commit -m "docs(per_token_quant_int8): record Hopper validation"
git push <FORK_REMOTE> fix/per_token_quant_int8-review
```

## 最终检查清单

- [ ] 已记录 Hopper 硬件和软件版本。
- [ ] 已记录 quick 和完整功能测试结果。
- [ ] 显存允许时，已记录大偏移测试结果。
- [ ] 已记录 F1 hint/no-hint benchmark，临时 patch 已回滚。
- [ ] 已记录 F2 原始/裁剪候选数和调优时间。
- [ ] 已记录 F2 结论：保留、精简或 expand。
- [ ] 已记录 core benchmark。
- [ ] No-Torch-fallback 检查通过。
- [ ] 进度文档已更新。
- [ ] 分支已推送到 review fork。
