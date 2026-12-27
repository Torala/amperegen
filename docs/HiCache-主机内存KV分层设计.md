# HiCache 主机内存 KV 分层设计

## 目标与边界

增加 CPU 主存缓存层，让显存中的活动 KV block 紧张时可以把冷前缀检查点迁到主存，后续请求命中后再恢复到 GPU。服务器基线按至少 128 GiB 物理内存设计。首版面向纯文本请求和 Qwen4，缓存对象沿用 AmpereGen 的 hybrid prefix checkpoint。主存用于缓存已计算状态，不把 CPU 内存映射成模型直接访问的 KV。A100 通过 PCIe 访问主存的延迟和带宽远低于 HBM，命中收益取决于被跳过的 prefill 工作是否大于恢复传输开销。

该设计不改变生成算法，不把 speculative decoding 的 draft-only 状态单独缓存，也不承诺所有模型立即支持。视觉请求暂时绕过主机缓存。

## 为什么必须保存 hybrid 状态

AmpereGen 当前缓存不仅是 KV。`PrefixCheckpoint` 同时持有 token ID、共享 KV block、模型状态 slot 和可能用于完整 prompt 命中的 logits。Qwen4 还需要 QSA index K、GDN SSM/conv、QSA 未完成 group 尾部、PLE token/conv 状态；启用 MTP 时还包括 MTP 状态。只把 attention K/V 移到主存会导致命中后模型状态与 token 前缀不一致，结果错误。其他模型也有自己的 GDN、SWA 或 sconv 状态，必须逐家族定义快照。

GPU KV block 由每层分离的连续数组组成，scheduler 的 `kv_blocks` 保存的是 GPU block 编号。主存命中不能直接把主存地址写进现有 block table。实现需要显式 restore，把数据复制到新分配的 GPU block，再恢复完整状态 slot。

## 分层结构

| 层 | 内容 | 角色 | 淘汰方式 |
|---|---|---|---|
| L0 GPU active | 正在运行请求的 KV 与状态 | 低延迟计算 | 请求结束或资源压力 |
| L1 GPU prefix | 现有 `PrefixCheckpoint`，共享 KV、状态 slot、exact-hit logits | 热前缀快速命中 | 现有 LRU |
| L2 Host HiCache | GPU checkpoint 的只读快照，按 token prefix key 查找 | 扩大可保留前缀容量 | host LRU / 字节预算 |
| L3 Storage | 首版不实现 | 跨进程持久化 | — |

L2 用 token ID 的哈希作索引，同时保存 token 数、完整 token ID 或可校验摘要，防止只凭哈希错误命中。每个快照包含模型/权重指纹、精度与配置、token ID、每模型 KV blocks、state snapshot、可选 logits 和完整性校验。进程重启后可选恢复仅在模型指纹和二进制快照版本一致时开放，首版可以先限定于进程生命周期。

## 写入和命中流程

1. 仅在请求达到现有 checkpoint 保存条件时创建 host 快照，包括 system-prefix 边界和 clean finish。快照先取得不可变引用或短暂 pin 住 GPU block/state，防止异步复制期间 LRU 回收或写入。
2. GPU 到主存使用固定数量的 pinned staging buffer，CUDA event 标记复制完成。后台线程随后写入 pageable host pool，立即归还 staging buffer。这样不需要把数十 GiB 的缓存全锁页，也避免 scheduler 热路径等待磁盘或分配内存。
3. 命中顺序先查 L1，再查 L2。选最长且状态快照完整的 token 前缀。预留活动 GPU KV blocks 和 state slot 后，以 pinned staging 分批恢复 KV，再恢复状态，event 完成后才能把请求交给调度器执行。只有显存完全命中且带有 logits slot 时才走当前 exact-hit 免 prefill 路径。L2 exact hit 若没有 logits，需要恢复后继续执行最后 token 采样。
4. L2 命中后可以提升回 L1，或只临时恢复给请求并在请求完成后按策略重新快照。L1 与 L2 共用全局 KV 容量预算，避免双份副本无限增长。
5. GPU block 分配失败时，优先迁移 host 可接收的冷 L1 checkpoint，再重试一次分配。若 checkpoint 正在使用、copy event 未完成、state 无法快照或主存预算不足，则走现有淘汰与 admission 逻辑。

所有 CUDA copy 均在 CUDA graph 外进行。GPU pool pointer 不变。锁页缓冲池采用有界队列与 backpressure，不能在请求 decode 路径同步等待主存复制。

## 容量估算

以当前 Qwen4 NVFP4 主模型为例，10 个 QSA 层每 16-token block 约需 80 KiB FP8 K/V 与约 10 KiB BF16 index K，合计约 90 KiB/block，即约 5.6 KiB/token。一个 128K-token KV 前缀约 0.7 GiB，另需每个 checkpoint 一份循环状态快照。Qwen4 仅 30 层 FP32 GDN SSM 就约 60 MiB/slot，conv、PLE、QSA tail 与 MTP 状态还会增加开销。因此短前缀或大量独立检查点可能由状态快照而非 KV 主导。实现前需以真实结构计算每模型字节数，并设总字节预算和最多 checkpoint 数。

普通 pageable 主存作为 L2 容量池，锁页 staging 默认小而固定。建议 `--host-kv-cache-gb auto` 在可见物理内存至少 128 GiB 且留有足够余量时，默认设置 64 GiB 主存缓存上限。启动时综合检查 `MemAvailable`、memlock 限制与 cgroup `memory.max`，确保模型/PLE 常驻内存、网关和系统保留空间之外仍有缓存预算；可用量不足时缩小预算并打印清晰的生效值，不能忽略 cgroup 限制。用户可用 `--host-kv-cache-gb 0` 关闭，或指定容量上限。不要用 `cudaHostAlloc` 一次性锁住完整 host cache，否则会挤压系统、PLE 页和网关进程。

## 淘汰与一致性

- L2 先采用近似 LRU。记录命中次数和上次命中时间，后续可以比较 LRU 与按 prefix reuse / restore bytes 评分的淘汰。
- 键包含模型权重 SHA/稳定指纹、模型架构、KV dtype、LoRA 身份与 scale、RoPE/上下文配置、token ID 和状态格式版本。LoRA 不同的 KV 禁止互相复用。
- 快照只读。KV block 仍按现有 copy-on-write 规则写入新活动请求。
- 取消请求或进程退出时等待已提交 CUDA event，释放 GPU 引用和 host entry，避免 DMA 使用已释放内存。
- 单个 prefix 可能对应多个状态边界。必须准确标记 checkpoint token 长度，不允许把未完整的 block 或不兼容的 recurrent state 当作可复用前缀。
- 出错时丢弃该 L2 项并回到完整 prefill，绝不返回部分恢复结果。

## 可观察性

逐请求响应与 `[cache]` JSON 应报告 `cache_tier`（`none`、`gpu`、`host`）、`cached_tokens`、`host_restore_ms`、`cache_hit_tokens_ratio`。Prometheus 增加 `amperegen_host_prefix_cache_hits_total`、`amperegen_host_cached_tokens_total`、`amperegen_host_cache_bytes`、`amperegen_host_cache_entries`、`amperegen_host_cache_restore_seconds` 与 eviction/restore failure 计数。GPU 与 host 命中分开统计，不能把 host restore 当成零耗时命中。

## 分阶段实现

1. **接口与 sizing**：抽象 checkpoint payload、模型 state snapshot/restore 虚接口、host byte budget、cache tier metrics。加入 `--host-kv-cache-gb auto|N`。128 GiB 主机的默认上限为 64 GiB，实际值受可用内存和容器限制裁剪。先完善每模型状态大小计算与 host-only plan 输出。
2. **Qwen4 同进程原型**：实现纯文本、无 LoRA、无视觉的 pinned staging + pageable pool。先支持 system-prefix checkpoint 和 clean finish，暂不做磁盘持久化、跨进程共享或 scheduler 重排。
3. **正确性验证**：比较 L2 命中与强制冷启动的逐 token 输出，覆盖 block 对齐/未对齐、MTP/DFlash2、greedy/sampling、取消、淘汰、host 预算不足和重复并发命中。
4. **A100 性能评估**：分别测 host hit restore 时间、被跳过 prefill 时间、TTFT、throughput、PCIe 吞吐、CPU/RAM、pinned bytes。按 4K/32K/128K/256K 公共前缀和 C=1/2/4 测试，并与 L1-only 对照。只有 host restore 后 TTFT 或聚合吞吐改善，才建议启用。
5. **扩展模型和 LoRA**：为每个模型补全状态快照，定义 LoRA 指纹与权重变化失效；确认后再启用。

## 与开源设计的对应

SGLang HiCache 的 RadixTree 用层级节点组织共享前缀，HiCache 再把主存、SSD 等容量层接入缓存管理。AmpereGen 可以借鉴“统一前缀索引、按层迁移、缓存感知淘汰和独立 cache metrics”，但 GPU checkpoint 同时含有 recurrent state，而且现有 scheduler 使用定长 block ID。首版以现有 checkpoint 为原子单元更容易保持正确性，后续再把多个 checkpoint 组织为 radix tree。

## 参考

- [SGLang HiCache System Design and Optimization](https://docs.sglang.ai/advanced_features/hicache_design.html)
- [SGLang HiCache](https://docs.sglang.ai/advanced_features/hicache.html)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)
