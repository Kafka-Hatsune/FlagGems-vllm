### PR Category

Operator, operator tests, benchmark

### Type of Change

New Feature

### Description

Adds `flaggems_vllm.per_token_quant_int8(x)` for FP16, BF16 and FP32 inputs. It returns an INT8 tensor shaped like `x` and one FP32 scale per token with shape `x.shape[:-1] + (1,)`. For each row the scale is `max(max(abs(x)), 1e-10) / 127`. Quantization follows vLLM’s halfway-away-from-zero rounding. The implementation supports strided 2-D inputs and higher-rank inputs whose leading dimensions can be flattened with a view.

The shared Triton kernel tunes vector width, warps, row grouping and splitting, with Hopper-specific tuning candidates. The current head adds a MetaX one-CTA-per-row path for `M >= 64` and `5120 <= N <= 16384`, with its own tuning candidates. The common operator file, its test file and its benchmark file match the earlier `21f430a` revision. MThreads uses the common fallback candidates.

### Issue

N/A

### Progress

- [ ] Code review complete.
- [x] Integrate the operator, backend configurations, tests and benchmark.
- [x] Retest the NVIDIA path against vLLM on H800 and H20.
- [ ] Follow up on the previously reported Hygon and PPU performance gaps.

### Validation

NVIDIA retest on December 6, 2026, at [`b452f523f`](https://github.com/flagos-ai/FlagGems-vllm/commit/b452f523f67f70536f11afd2e93c658a6e6306b5). H800 and H20 both ran the shared PR operator. The tests compare both quantized values and FP32 scales with the installed vLLM Triton operator using zero absolute and relative tolerance. H800 used the FlagOS vLLM build with its `fl` platform plugin.

| Device | SMs | PyTorch | FlagTree/Triton | vLLM | Test suite | Result |
| --- | --- | --- | --- | --- | --- | --- |
| NVIDIA H800 | 132 | `2.11.0+cu130` | `3.6.0` | `0.24.0+flagos` | full | 320 passed, 0 skipped |
| NVIDIA H20 | 78 | `2.11.0+cu130` | `3.6.0` | `0.24.0` | `--quick` | 149 passed, 0 skipped |

```bash
# H800
python -m pytest -q tests/test_per_token_quant_int8.py --record none
# H20
python -m pytest -q tests/test_per_token_quant_int8.py --quick --record none
```

### Performance

Speedup is **vLLM Triton latency / FlagGems-vllm latency**. The H800/H20 baseline rows use CUDA Graph replay; the fix-branch rows use kernel mode. Each GPU used its own fresh compiler and autotuning caches for validation and then reused them for benchmarking. The arithmetic mean weights each shape/dtype pair equally, following this PR’s original aggregation.

```bash
# H800 — 27 shapes × 3 dtypes
python -m pytest -s -q benchmark/test_per_token_quant_int8.py --level comprehensive --mode cudagraph --warmup 20 --iter 100
# H20 — 5 shapes × 3 dtypes
python -m pytest -s -q benchmark/test_per_token_quant_int8.py --level core --mode cudagraph --warmup 20 --iter 100
# Fix branch — core shapes, kernel mode (H20/MetaX)
python -m pytest -s -q benchmark/test_per_token_quant_int8.py --level core --warmup 10 --iter 20
# Fix branch — comprehensive, kernel mode (Hygon)
python -m pytest -s -q benchmark/test_per_token_quant_int8.py --level comprehensive --warmup 10 --iter 20
```

| Device | Set | Measurements | Min | Max | Arithmetic mean | Speedup < 0.90× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H800 | comprehensive | 81 | 0.922× | 1.839× | 1.062× | 0 / 81 |
| H20 | core | 15 | 0.918× | 1.183× | 1.071× | 0 / 15 |
| H20 (fix branch) | core | 15 | 0.994× | 1.158× | — | 0 / 15 |
| MetaX C550 | core | 15 | 0.985× | 1.270× | — | 0 / 15 |
| PPU-ZW810E | core (BF16) | 5 | 1.020× | 1.230× | 1.130× | 0 / 5 |
| Hygon BW | comprehensive | 81 | 0.736× | 2.839× | 1.054× | 5 / 81 |

All 96 NVIDIA CUDA-Graph measurements reached 0.90×. On the fix branch, all H20, MetaX, and PPU core measurements reached 0.90×. Hygon comprehensive had 5/81 below 0.90×; a longer recheck moved 4 of those 5 points above 0.90×, while FP16 `(512, 8192)` remained 0.805×. PPU covers BF16 default shapes; Hygon uses vendor vLLM 0.8.5 `lmslim` as the latency baseline.

| Device | Dtype | Shape | vLLM (µs) | FlagGems-vllm (µs) | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| H800 | BF16 | `(7, 512)` | 1.25 | 1.35 | 0.922× |
| H20 | BF16 | `(7, 512)` | 1.13 | 1.23 | 0.918× |

<details>
<summary>H800 · comprehensive — speedup vs. vLLM</summary>

| Shape (M, N) | BF16 | FP16 | FP32 |
| --- | ---: | ---: | ---: |
| `(7, 512)` | 0.922× | 1.030× | 1.041× |
| `(7, 4096)` | 1.046× | 1.015× | 1.045× |
| `(83, 512)` | 1.036× | 1.004× | 0.998× |
| `(2048, 4096)` | 1.057× | 1.130× | 1.839× |
| `(2048, 13824)` | 1.006× | 1.007× | 1.013× |
| `(7, 5120)` | 1.105× | 1.046× | 1.119× |
| `(7, 13824)` | 1.060× | 1.055× | 1.211× |
| `(83, 4096)` | 1.032× | 0.988× | 1.039× |
| `(83, 5120)` | 1.044× | 1.079× | 1.069× |
| `(83, 13824)` | 1.013× | 1.014× | 1.025× |
| `(2048, 512)` | 1.010× | 1.201× | 0.983× |
| `(2048, 5120)` | 1.280× | 1.305× | 1.045× |
| `(1, 128)` | 0.999× | 1.008× | 0.999× |
| `(1, 2048)` | 1.033× | 1.006× | 1.031× |
| `(1, 8192)` | 1.217× | 1.043× | 1.190× |
| `(16, 2048)` | 1.013× | 1.002× | 0.995× |
| `(32, 4096)` | 1.048× | 0.990× | 1.061× |
| `(64, 8192)` | 1.018× | 0.991× | 1.102× |
| `(128, 1024)` | 1.021× | 1.023× | 0.991× |
| `(256, 2048)` | 1.029× | 1.004× | 1.008× |
| `(512, 8192)` | 0.955× | 0.967× | 1.031× |
| `(1024, 4096)` | 0.993× | 0.965× | 1.057× |
| `(4096, 2048)` | 1.315× | 1.313× | 1.296× |
| `(4096, 4096)` | 1.148× | 1.148× | 1.005× |
| `(4096, 8192)` | 1.002× | 1.002× | 1.006× |
| `(128, 4097)` | 1.019× | 1.027× | 0.956× |
| `(7, 5137)` | 1.056× | 1.036× | 0.978× |

</details>

<details>
<summary>H20 · core — speedup vs. vLLM</summary>

| Shape (M, N) | BF16 | FP16 | FP32 |
| --- | ---: | ---: | ---: |
| `(7, 512)` | 0.918× | 1.034× | 1.019× |
| `(7, 4096)` | 1.091× | 1.040× | 1.104× |
| `(83, 512)` | 1.044× | 1.037× | 1.008× |
| `(2048, 4096)` | 1.123× | 1.183× | 1.155× |
| `(2048, 13824)` | 1.142× | 1.132× | 1.040× |

</details>
