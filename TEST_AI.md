# 给测试 AI 的执行步骤 · A100 40GB / Qwen4 Pi

目标是验证开发版能否在同一张空闲 A100 上分别以原权重和 Pi 权重完成生成。使用 Ubuntu 22.04 x86_64、Python 3.10+ 和现有 NVIDIA 驱动。保留原离线包和线上进程，勿占用生产端口 10003/10004，勿更改驱动、系统设置或自动上传结果。遇错停止并保留现场。

## 1. 从解压后的测试包根目录执行

使用完整 tar 包和同名 .sha256 文件。在上级目录先用 sha256sum -c 核验外层文件，解压到新目录。以下命令在同一个 Bash 中运行。GitHub 只提供源码，缺少离线包的二进制、适配器和 a100 目录。

~~~bash
set -euo pipefail
bundle=/disk19T/AI/model_scope/AmpereGen-0.3.2-A100-Offline
sha256sum --quiet -c SHA256SUMS
cat REVISION
bash a100/collect.sh "$bundle" --mode plan
python3 -B a100/collector/pi_smoke.py "$bundle" --check-only
nvidia-smi
free -h
~~~

首次运行若原包无 runtime，会从其 01-runtime 展开运行库到 a100/.runtime。plan 仅核验清单、尺寸和分词。CPU_CHECK_ONLY 表示已用真实 BF16 和 FP32 数据做内存合并。查看 check.log，应为 projections=40 rank=32 multiplier=2，changed_bf16 大于零。以上均不表示已推理。

## 2. 顺序验证两次整模启动

核对空闲的物理卡编号。脚本要求整张 A100 40GB、MIG 关闭、无计算任务、空闲显存至少 35000 MiB，主机及容器可用内存至少 24 GiB。无空闲卡则报告阻塞。下方 2 仅为示例。

~~~bash
gpu=2
python3 -B a100/collector/pi_smoke.py "$bundle" --gpu "$gpu"
~~~

脚本用临时回环端口依次启动 base 和 pi，各发送算术与代码两次非流式请求。两组均用 CPU PLE、BF16 dense、无投机、无前缀缓存、上下文 4096、单并发、温度 0。启动最长 900 秒，请求最长 300 秒。脚本只清理自己启动的进程。若发生 OOM、CUDA 700、空输出、服务退出或参数不符，立即停止后续测试，不复用异常进程。

## 3. 判断并交付

- 读取终端打印的 a100/results/pi-*/summary.json。GENERATED_BOTH 才表示两组都返回可见文本、有效 token 计数、正常结束且算术回答为 42。检查 pi/engine.log 的 loaded projections=40 和两份 server.json 的 lora_projections 分别为 0、40。人工核对第二题是否实现加法，不执行生成代码。
- 保存本轮目录下的 check.log、命令、服务参数、engine.log、请求、响应、GPU 监控和 summary.json。失败时一并记录退出码、最后成功阶段和首条报错。反馈本轮目录与 REVISION，检查主机标识后再交给用户。不要附带模型、适配器、运行库或其他会话数据。
- 这两题只测可运行性。Pi 质量评估需固定 pi 版本、工具、任务快照、推理档位和预算，以相同任务重复比较通过率、每个成功任务消耗的 token 和时间。答案相同也可能正常。不要用这两题估算吞吐提升。
- 若还需性能回归，按 A100-测试说明.md 运行 retest，它不加载 LoRA。按 A100长上下文回归说明.md 单独验证 84K，记录首字延迟、解码速度、并发吞吐、显存峰值和输出差异。短请求通过不能证明 CUDA 700 已解决。

## 手动启动 Pi 版

新版与原离线包的速度对照、环境要求、指标解释和结果回传步骤见 [A100性能测试与回传.md](A100性能测试与回传.md)。

在上述检查完成且卡仍空闲时使用，先确认 18081 未占用。移除两个 LoRA 参数并重启即可恢复基线。服务端每次仅加载一个适配器，不能按请求切换。

~~~bash
rt="$bundle/runtime"
if [ ! -d "$rt" ]; then rt="$PWD/a100/.runtime"; fi
CUDA_VISIBLE_DEVICES="$gpu" LD_LIBRARY_PATH="$rt/lib/amperegen" build/sm80/amperegen \
  --model-path "$bundle/03-models/Qwen4-35B-A3B-NVFP4" --host 127.0.0.1 --port 18081 \
  --vision off --ple-offload cpu --embed-offload gpu --dense-fp8 off --no-spec --no-prefix-cache \
  --context-length 4096 --chunked-prefill-size 1024 --max-running-requests 1 --kv-pool-gb 1 \
  --lora-path "$PWD/adapters/pi" --lora-scale 1
~~~
