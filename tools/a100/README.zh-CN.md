# AmpereGen 在 A100 40 GB 上的 DFlash2 对照实验

基于 [v0.3.2](https://github.com/sunjeewa/amperegen/tree/46d15d73a3e31356d1a8e11baf032a18132b284e) 开发。实验只扩展 amperegen_test，保留现有 HTTP 服务和模型。快速筛选回答一个问题：固定相同的目标模型和输出长度，DFlash2 每步验证 4、6 或 8 个位置时，哪种配置生成相同内容用时最少？

## 在目标机上使用独立包

把压缩包解到离线包之外的新目录，在解压出的目录内执行。包内不含权重和 cuBLAS，脚本会复用原离线包已解压的 runtime/lib/amperegen。默认目录可改为实际路径。

```bash
sha256sum -c SHA256SUMS
bundle=/data/AmpereGen-0.3.2-A100-Offline
bash tools/a100/run.sh "$bundle" plan
```

plan 只读取分词器、聊天模板和提示词，检查草稿文件是否存在，不加载模型到 GPU。fast 和 slow 是独立 GPU 作业，只在另一张空闲的完整 A100 40 GB 上运行。脚本检查 GPU 编号、空闲显存、MIG 和计算进程，使用 GPU UUID 绑定设备。它不会关闭其他服务。需要约 20.5 GB 锁页主存供 PLE 使用，建议机器保留足够加载余量。

```bash
# 最后一个参数是 nvidia-smi 中空闲卡的编号
bash tools/a100/run.sh "$bundle" fast 0
# 快筛通过的候选再复测。下面以 b4 为例，保留对照
CANDIDATES=b4,control bash tools/a100/run.sh "$bundle" slow 0
```

每次单独建立 a100-fast-* 或 a100-slow-* 目录。保留 manifest.txt、engine.log、probe.log。有工具仓库时，可提前设置 KIT 环境变量自动产生 report.json，或将日志带回开发机再分析。脚本默认使用六条公开示例，VISITS=/path/to/prompts.txt 可以切换为自己的 UTF-8 纯文本，每行一条用户消息，至少三条。只把非敏感、能代表实际工作的提示词用于测试。

## 如何读结果

- 单进程、单卡、单路，目标稠密层 BF16、CPU PLE、greedy、关闭思考、启用 CUDA Graph。每次重新预填充同一条输入。每个块长首次预热建图，后续复用。每条提示先运行一次普通 q=1，再逐 token 核对全部输出。若不一致，整轮停止，禁止作为性能结论。
- b8 为基线，control 也用 b8。默认交错顺序是 b8、b4、b6、control、control、b6、b4、b8。fast 重复 3 轮，slow 重复 7 轮，每次固定 128 个输出 token，包含预填充产生的首 token。为保持相同工作量，沿用原测试程序固定长度生成规则，遇 EOS 仍继续。
- DECODE 行的 us_token 是首 token 之后的解码墙钟时间除以 127，越低越好，包含每步 CPU/GPU 同步。末步超出长度的 token 不计入分母。tau 为实际提交 token 数除以步数，包含锚点和末步超额提交。ms_step 为每步耗时。不要只根据 tau 选配置。
- 使用 [engine-tuning-kit b897a94](https://github.com/1314521gjy/engine-tuning-kit/tree/b897a9495c4224f83fd91e6778496edfec78e793/tools/kernel-iter) 的 measure 和 screen。这里的 KI 耗时单位是微秒/有效输出 token，exact 代表整段 token ID 相同，不能证明每层浮点结果逐字节一致。外部工具不随包分发。
- 工具按两端 b8 的 p10 漂移识别不稳定样本。另设本实验的 A/A 检查，control 有效样本不足 3、整体中位比值偏离 1 超过 2% 或被判稳健胜时，状态为 repeat_noisy_control，退出码 2。没有 GPU 抢占计数，不能排除所有系统噪声。
- fast_keep 仅供复测。slow 的 passed 要求至少 3 个稳定样本、耗时中位比值小于 1、至少 3 个样本的候选 p90 低于基线 p10、配对胜率至少 0.55。leaning 继续复测。即使 passed 也需要在 HTTP 真实负载上验证。

```bash
# 开发机仓库根目录，KIT 指向固定版本的外部工具仓库
export KIT="$PWD/build/engine-tuning-kit"
python3 tools/a100/report.py /path/to/probe.log --kit "$KIT"
python3 tools/a100/test_report.py -v
```

## 下一轮的选择依据

1. 先冻结原包 b8、chunk 2048、KV 4 GiB、上下文 32768、活动请求上限 4、前缀槽 4。记录驱动、时钟、功耗限制、GPU UUID、二进制和语料哈希。用原版 --test-qwen4-dflash 和 --profile-qwen4-prefill 分项计时，分别记录 propose、verify、MoE、HC、GDN、QSA、PLE 和 LM Head。按测得耗时占比安排工作。
2. 单路用本探针判断每步耗时与草稿命中率之间的取舍。探针使用原测试工作区、2 GiB KV、1024 token 预填充分块，提示加输出及安全余量限制为 4096，跨越 2051 时整轮采用稀疏上限提示。六条短样本不覆盖长上下文、采样、前缀缓存及排队。实际服务仍需在相同 GPU 上分别启动各组参数，复用 launch.sh 预演所得参数并单独调整一个变量。
3. 并发验证实际同批请求数 B 和 T=B×block。T≤8 走快速融合，9–16 走普通分组，超过 16 转大批内核。重点对照 B=2 时的 b4 与 b8、B=4 时的 b4 与 b8。用 tools/bench_standard.py 分开记录 C=1/2/4 的每用户 tok/s、总输出 tok/s、TTFT 和 TPOT 的中位数与 P95。实际批量以日志为准。
4. 长输入另测 512、4096、8192、16384、接近 32K 并预留输出空间。区分冷输入与共享前缀命中，记录 PP tok/s、首 token、并发尾延迟、峰值显存及错误。一次只调整 chunk 2048/4096/8192。Dense FP8 属于改变目标精度的单独实验。
5. 若 GPU 时间线显示调度间隙，先查 scheduler.cpp 的元数据拷贝和同步。若目标验证中 MoE 占比高，再评估 qwen4_moe.cu 的 W13 分组内核。保持 K 归约次序，成组比较 WARPS_N=2、BN=32、256 线程与 1、16、128 线程。另测预取距离，保留真实路由和权重，使用独立逐字节数值校验。b4/b6 结论不能替代这一步。若某项占比 f，局部加速 s 倍，总体理论上限按 1/(1-f+f/s) 估算。

## 从源码构建

Ubuntu 22.04、CUDA 12.8、CMake、Ninja、PCRE2、utf8proc、GoogleTest。按目标机选择 80-real，开发机双架构可用 80-real 和 89-real。

```bash
cmake -S . -B build/sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80-real -DAMPEREGEN_PORTABLE=ON \
  -DAMPEREGEN_STATIC_DEPS=ON -DAMPEREGEN_BUILD_TESTS=ON
cmake --build build/sm80 -j 4
ctest --test-dir build/sm80 --output-on-failure
```
