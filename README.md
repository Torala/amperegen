# AmpereGen A100 · Qwen4 Pi LoRA

基于 [sunjeewa/amperegen](https://github.com/sunjeewa/amperegen) [v0.4.0 (18f0535)](https://github.com/sunjeewa/amperegen/releases/tag/v0.4.0)。本分支增加 A100 复测工具、Qwen4 分块与 PLE 调整、可选 MoE 和投机验证实验，以及启动时 Pi LoRA 合并。下文保留上游说明和性能数据。当前开发版的 A100 结果需在目标卡上单独验证。

**离线测试包请先读 [TEST_AI.md](TEST_AI.md)**。GitHub 仅含源码。自行编译后准备 Qwen4-35B-A3B-NVFP4 和 [Pi 适配器](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted)，可单独验证权重。

~~~bash
build/sm80/amperegen --model-path "$MODEL" --lora-path "$ADAPTER" --lora-scale 1 --check-lora
~~~

正常启动时去掉 --check-lora，在既有服务命令后加 --lora-path DIR --lora-scale 1。只支持与 Pi 相同的 PEFT 布局，10 个 QSA 层全套 Q/K/V/O，FP32 A/B，统一 rank 1 至 256。用 FP32 计算 W + scale × alpha/r × BA 后舍入 BF16，再沿用原装载路径。A100 建议先用 --dense-fp8 off --vision off。不会改写原模型或修改草稿权重。关闭时省略两个 LoRA 选项并重启。无热切换、DoRA、RSLoRA 或多适配器叠加。Pi 面向任务质量与 token 使用量，需另测实际收益。

---

# amperegen

[![CI](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml/badge.svg)](https://github.com/sunjeewa/amperegen/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

High-speed C++20/CUDA multimodal LLM inference engine with native NVFP4, Vision (ViT), DFlash2/MTP speculative decoding, and hybrid prefix caching for NVIDIA GPUs (RTX 3090/4090/5090, CMP 170HX, A100).

Single binary. Zero Python runtime. OpenAI-compatible HTTP/SSE server with vision (`image_url`) and streaming tool calls for local apps and coding agents.

## Performance Highlights

End-to-end OpenAI HTTP/SSE (`tools/bench_standard.py --preset standard`, `temp=0.0`):

| Model & GPU | VRAM | Avg Decode (6-domain) | Peak Decode | Prefill (8K) | 8K Warm Cache | `C=8` Agg | KV Pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** + DFlash2 (`RTX 5090`, 600W) | 32 GB | **577 tok/s** | **910 tok/s** | **21.6K tok/s** | **41 ms** (10.2x) | **1,052 tok/s** | 394K |
| **Qwen4-35B-A3B** + DFlash2 (`RTX 4090`, 450W)\* | 24 GB | **470 tok/s** | **757 tok/s** | **14.2K tok/s** | 67 ms | 327 tok/s (`C=2`) | 135K-185K |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 80GB`, 250W)\*\* | 80 GB | **410 tok/s** | **662 tok/s** | **17.8K tok/s** | **63 ms** | **697 tok/s** | 1.58M |
| **Qwen4-35B-A3B** + DFlash2 (`CMP 170HX 64GB`, 210W) | 64 GB | **349 tok/s** | **519 tok/s** | **12.0K tok/s** | **99 ms** (7.9x) | **541 tok/s** | 1.18M-2.37M |
| **Muse-Glimmer-1.5-30B** (dense) + DFlash2 `b=16` (`CMP 170HX 80GB`) | 80 GB | **252 tok/s** | **632 tok/s** | **3.1K tok/s** | **258 ms** (11.3x) | **322 tok/s** | 645K |

*\*RTX 4090 measured with `thinking=off` using the automatic 24 GB offload profile (same auto-profile used on RTX 3090 24 GB). \*\*Unlocked 80 GB / 126-SM CMP 170HX running full Qwen4 + PLE 100% in VRAM. Muse-Glimmer-1.5-30B-NVFP4 + Vision + DFlash2 (`18.4 GiB` weights) also runs 1080p image understanding at `330 tok/s`.*

### RTX 5090 Engine Comparison (`Qwen4-35B-A3B`, single 32 GB GPU)

| Engine | Weights / Spec | Avg Decode | Peak Decode | Prefill (8K) | `C=8` Agg | Boot |
|---|---|---:|---:|---:|---:|---:|
| **amperegen** | NVFP4 + DFlash2 | **577 tok/s** | **910 tok/s** | **21.6K tok/s** | **1,052 tok/s** | 21s |
| **amperegen** | NVFP4 + built-in MTP | **441 tok/s** | **680 tok/s** | **22.1K tok/s** | **911 tok/s** | 20s |
| Strata v0.2.30 | GGUF `UD-Q4_K_XL` + MTP | 291 tok/s | 368 tok/s | 11.2K tok/s | 356 tok/s | 15s |
| llama.cpp (`sm_120`) | GGUF `UD-Q4_K_XL` + MTP-3 | 247 tok/s | 299 tok/s | 5.1K tok/s | 281 tok/s | 6s |
| llama.cpp (`sm_120`) | GGUF `UD-Q4_K_XL` Vanilla | 176 tok/s | 183 tok/s | 6.3K tok/s | 323 tok/s | 5s |
| Tortoise v0.1.4 | NVFP4 + MTP-2 | 222 tok/s | 259 tok/s | 10.2K tok/s | 283 tok/s | 5s |
| TensorFold v1.4.2 | NVFP4 + DFlash2 | 89 tok/s | 121 tok/s | 0.3K tok/s | 47 tok/s | 23s |

*SGLang 1.0 and vLLM 0.35 nightly did not complete on 32 GB `sm_120`. Full results, per-domain numbers, and CMP 170HX vs SGLang/vLLM comparisons are in [docs/BENCHMARK.md](docs/BENCHMARK.md).*

## Quick Start

**1. Install** a prebuilt Linux package (`.deb`, `.rpm`, or `.tar.gz`) from [GitHub Releases](https://github.com/sunjeewa/amperegen/releases), or build from source:

```bash
sudo dpkg -i amperegen-full_*.deb   # bundles cuBLAS (no CUDA toolkit needed)
```

**2. Run** an OpenAI-compatible server (24 GB and 32 GB GPUs auto-configure offload and KV sizing):

```bash
amperegen \
  --model-path /path/to/Qwen4-35B-A3B-NVFP4 \
  --draft-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --host 0.0.0.0 --port 8000
```

**3. Query** via any OpenAI client or coding agent (`http://127.0.0.1:8000/v1`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

前缀缓存命中数会出现在非流式响应的 `usage.prompt_tokens_details.cached_tokens`。流式请求设置 `stream_options.include_usage=true` 后，最终 usage chunk 也会带此字段。服务端 stderr 会为每个完成请求输出 `[cache]` JSON 行，含 `request_id`、`prompt_tokens`、`cached_tokens`、`cache_hit_tokens_ratio` 和 `cache_hit`，网关可以按行解析，无需扫描普通文本日志。缓存命中率是本请求复用的输入 token 数除以输入 token 数。

See [INSTALL.md](INSTALL.md) for source builds (Linux, Fedora 44, Windows/RTX Spark), per-GPU recipes (3090, 4090, 5090, CMP 170HX, A100/PRO 6000), systemd units, and coding agent setup.

## Supported Models

Model family and quantization format are auto-detected from `--model-path`:

| Model | Format | Min VRAM | Vision | Speculative Draft |
|---|---|---:|---|---|
| [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | NVFP4 MoE + FP8 PLE | 21.0 GB (`--dense-fp8` + CPU PLE) | Native 27L ViT (`--vision`) | [`DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`b=8`) or built-in MTP |
| **Muse-Glimmer-1.5-30B** (NVFP4 / BF16) | Packed NVFP4 (or BF16) dense | 14.8 GB (+1.87 GB draft, +1.64 GB ViT) | Native 50L ViT (`--vision`) | DFlash2 assistant (`b=16`, NVFP4) |
| [`Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | FP8 (block-128) | 30.8 GB | - | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4) | INT4 (W4A16 g128) | 19.0 GB | - | [`DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | NVFP4 + MXFP8 | 17.6 GB | - | Built-in DSpark MTP |

## Documentation

- [INSTALL.md](INSTALL.md) - Packages, source builds, GPU recipes, systemd, API and coding agent setup
- [AGENTS.md](AGENTS.md) - Quick reference for AI agents installing, developing, testing, and benchmarking
- [docs/BENCHMARK.md](docs/BENCHMARK.md) - Full multi-GPU and multi-engine benchmark tables
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - Custom CUDA kernel and serving architecture
- [docs/A100-优化方向与缓存命中.md](docs/A100-优化方向与缓存命中.md) - A100 测量结论、候选优化和缓存命中接口
- [docs/HiCache-主机内存KV分层设计.md](docs/HiCache-主机内存KV分层设计.md) - 使用主存扩展 prefix KV 缓存的分层设计

## License

[Apache-2.0](LICENSE) (see [THIRD_PARTY.md](THIRD_PARTY.md) for third-party notices).
