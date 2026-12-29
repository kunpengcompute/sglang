# Qwen 稀疏 Mamba Checkpoint（extra_buffer）

## 功能

Qwen3.8 的 GDN 线性注意力层不能像全注意力 KV 那样按任意前缀复用：默认只有序列末尾或 decode 的 256-token 边界存有一份状态。

开启本特性后，prefill 会每隔 `stride` 个 token 顺带保存一份 GDN 的 Conv + SSM 状态（checkpoint）。Radix Cache 因此可以命中长 prompt 内部的这些位置：

- 前缀命中粒度从 256 token 降到 64 token；
- 相同前缀的后续请求少算 prefill；
- checkpoint 在同一次 GDN 计算中产出，不额外重算。

适用平台：Kunpeng 920F + Qwen3.8，且 `SGLANG_KUNPENG_QWEN=1`。

## 最佳配置

前提：`sgl-kernel` 已包含 `qwen36_gdn_prefill_parallel_with_multi_track_workspace` 符号；多 NUMA 副本需要同步更新，否则启动会直接报 `ValueError`。

```bash
# 服务参数
--page-size 64
--chunked-prefill-size 2048
--max-running-requests 16
--mamba-scheduler-strategy extra_buffer
--mamba-checkpoint-stride-pages 8      # stride = 8 × 64 = 512 token
--mamba-track-interval 256
--max-mamba-cache-size 128             # 必须显式设置，见下文
```

使用 Qwen 部署工具时，在模型配置里设置 `QWEN_PREFIX_CACHE=1`（主状态默认在 DDR），
`run.sh start` 会去掉 `--disable-radix-cache`，并传入 `--mamba-scheduler-strategy extra_buffer`、640 个 slot 和
8 页（512 个 token）的 stride；`CONTEXT_LENGTH` 大于 270336 时 stride 改为 32 页，slot 数不变。
640 个 slot 可覆盖 2 并发 128k/1k 或 4 并发 64k/1k 的互不相同请求。
共同前缀短于 512 个 token 时，需要像上面这样直接用服务参数把 stride 调小。

```bash
# 环境变量
export SGLANG_USE_CPU_920F=1
export SGLANG_KUNPENG_QWEN=1
export SGLANG_ENABLE_HBW_POOL=1
export SGLANG_KUNPENG_MAX_SEQ_NUM=2048
export SGLANG_KUNPENG_COLLECTIVE_MAX_TOKENS=4096
export SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=0   # 0/1 均可；=1 减少图数量但按 2 的幂多算 token

# 需要 prefill 图回放时再加
export SGLANG_ENABLE_GRAPH_CAPTURE=1
export SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH=1
export SGLANG_KUNPENG_QWEN_PREFILL_BACKEND=kutacc
export SGLANG_KUNPENG_QWEN_SHARED_PREFILL_KV=1
```

## 为什么这么配置

| 配置 | 原因 |
| --- | --- |
| `--mamba-checkpoint-stride-pages 1` | `page_size=64` 时 stride=64，命中粒度最细。stride 必须是 `max(64, page_size)` 的整数倍；128 个 slot 下 checkpoint 占用较快，若出现频繁淘汰或 `Not enough space for mamba cache`，改成 4（stride=256）可把槽位消耗降到 1/4 |
| `--chunked-prefill-size 2048` | 图捕获最多 64 行，`行数 = batch tokens / stride + batch_size`。2048/64 + 16 = 48 ≤ 64，stride=64 时仍能进图；若 chunk=4096，则 64 + 16 = 80 超限，只能回退 eager |
| `--mamba-track-interval 256` | decode 侧的粗粒度兜底。必须是 page_size 的倍数，MTP 下还要 ≥ draft tokens；256 能被 64 整除，checkpoint 网格对齐 |
| `--page-size 64` | 与 `FLA_CHUNK_SIZE=64` 一致，checkpoint 只能落在 64-token 边界 |
| `MAX_SEQ_NUM=2048` | 让所有 prefill batch 落进同一个 SHM small 缓存。超过该值会走 large 分支逐级分配，图捕获占满池后容易出现 `Not enough shared memory ... remain 0`；设为 chunk 大小即可，不要盲目调大 |
| `COLLECTIVE_MAX_TOKENS=4096` | 单批 collective 行数上限，与图捕获的 4096 token 上限对齐 |
| `EXTEND_POWER_2_PADDING` | 0/1 均可。=0 不额外计算；=1 按 2 的幂桶 pad，减少 EXTEND 图数量，但多出的行仍参与 GEMM，prefill 计算量会增加。仓库 `env_base.sh` 默认 1 |
| `--max-mamba-cache-size 128` | 必须显式设置。不设时按 `--mamba-full-memory-ratio 0.9` 自动计算，得到的 slot 数会超出 HBW 池最大连续空闲块，启动阶段直接报 `HBW pool exhausted`。128 是当前验证值；调大前先确认 HBW 池有空闲块（或按下一节改用 DDR 状态池），调小会减少可缓存的 checkpoint 数 |

## 怎么确认生效

```bash
grep -i "\[graph\]" <log> | tail -20
grep -i "cached-token" <log> | tail -20
```

- `[graph] captured mode=EXTEND total_tokens=N`：该形状已捕获，后续直接回放；
- `[graph] decline ... reason=checkpoint_plan_unavailable`：该形状行数超限或窗口越界，回退 eager，结果仍正确；
- `#cached-token: N`：实际命中长度。841 token 的 prefill、stride 64 时最大对齐点是 832。

## 已知限制

- 短 batch 没有 64 对齐点，不产生 checkpoint，也不新写 Radix Cache；
- stride 越小，checkpoint slot 越多，容量不足会频繁淘汰，命中率下降；
- `no_buffer` 模式不支持本特性；
- `SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=1` 需要包含多 checkpoint padding 适配的 sgl-kernel；旧内核会在首个 checkpoint 批次报 `GDN extend requires complete live token coverage`。

## 调大 `--max-mamba-cache-size`

Qwen3.8-27B / TP16 下每个 slot 的主状态（conv + SSM）约 9.18 MiB：

   48 个 linear 层 × (conv 640×3×2 B + SSM 3×128×128×4 B) = 9,621,504 B / slot

因此 `--max-mamba-cache-size 128` 的主状态池（含 padding slot，共 129 个）约 1.16 GiB。920F 上这块内存默认放在 DDR
（`SGLANG_KUNPENG_MAMBA_STATE_DDR=1`，用 `torch.zeros` 分配），其他 HBW 住户不动，`--max-mamba-cache-size` 不受 HBW
剩余连续块的限制。设为 `0` 可以回到 HBW 池，此时这块连续内存从 `KunpengHBWPool` 的 4000 MiB/rank 池里切，
同一块池还被常驻权重（W8A8 约 1.6 GiB/rank，实际值见启动日志 `[HBW weights] moved non_expert=`）、
KV 换入镜像、MTP checkpoint 和图 arena 占用，能放下多少个 slot 取决于这些住户：开启 KV 换入镜像（约 1050 MiB）后，
连 8 个 slot 都给图 arena 剩不下 174 MiB（见下文）；放不下的 slot 数会在分配时报 `HBW pool exhausted`。
总预算 4000 MiB 和每 HBM NUMA 的大页数
由 `SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB` 与部署工具固定，不能只调 `--mamba-full-memory-ratio` 放大。

```bash
# 默认已是 1，设为 0 则回到 HBW 池
export SGLANG_KUNPENG_MAMBA_STATE_DDR=1
# MTP checkpoint 仍按它自己的开关摆放；想一起放 DDR 再设：
export SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=0

# 128 → 384 个 slot：主状态约 3.45 GiB DDR
--max-mamba-cache-size 384 --max-running-requests 8
```

`--max-mamba-cache-size S` 实际分配 `S + 1` 个 slot。`handle_max_mamba_cache` 会把这块内存从每 rank 的 KV
预算里扣掉（`total_rest_memory - mamba_state_memory`）。KV 池取扣除后的 profiled 容量与
`--max-total-tokens` 中较小的那个：profiled 容量较小时，KV 池随之缩小；设置了 `--max-total-tokens`
（单节点配置为 358400）且仍低于 profiled 值时，KV 池保持不变，多出的 Mamba 状态会额外占用 DDR，需要确认
DDR 有余量。以上针对每 rank 独立 KV 池的部署（当前 Qwen 部署工具的默认配置）。开启
`SGLANG_KUNPENG_KV_SHARE_GROUP` 后，KV 预算取 profiling 时 NUMA 节点的空闲内存，不包含 Mamba 状态，
DDR 模式下可能超卖。

`--max-mamba-cache-size` 必须显式给出。未指定时，框架按 `--mamba-full-memory-ratio`（默认 0.9）把每 rank
剩余预算的约 47% 分给 Mamba 状态：HBW 模式下这个数通常放不进 HBW 池，启动时报 `HBW pool exhausted`；
DDR 模式下能够放下，但会静默占用近一半的 KV 预算。

Mamba 状态的读写随之改走 DDR。一次实测（Qwen3.8-27B / TP16，16k 输入、1k 输出、单请求）：TTFT 增加约
300 ms，TPOT 增加约 1 ms。TTFT 的增量主要来自 prefill 期间写入 stride checkpoint 的流量：16k 输入按 256 个
token 一份要写 64 份、约 590 MiB，调大 `--mamba-checkpoint-stride-pages` 可以等比例减少。前缀命中节省的
prefill 时间通常远大于这个代价；以冷启动 prefill 为主的负载需要自行权衡。DDR 状态所在的 NUMA 节点由首次
触页的线程决定，实测落在 rank 的本地节点；透明大页为 `always` 时自动生效，不需要额外设置。

启动日志会打印实际占用：

```text
Mamba cache state: max_mamba_cache_size=384 backing=cpu-ddr per-slot=9.18 MiB main-state=3.45 GiB (includes the padding slot)
```

如果仍要把 Mamba 状态留在 HBW，只能先腾出同一 4000 MiB 池里的其他住户（按收益从大到小）：
`SGLANG_KUNPENG_HBW_RESIDENT_NON_EXPERT_WEIGHTS=0`（权重约 1.6 GiB/rank）、`QWEN_KV_SWAP=0`
（KV 换入镜像）、`SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=0`（MTP checkpoint，8 并发/4 draft token 约 0.32 GiB，即 330 MiB）、
`SGLANG_KUNPENG_HBW_RESIDENT_GRAPH=0`（图 arena，约 0.17 GiB）；这些都会以吞吐/时延为代价。

HBW 池还必须给图捕获缓冲区留出连续空间，大小由 `SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB` 决定（混合部署为 174 MiB）。
留不够时服务可以启动，但第一条请求会报 `Insufficient contiguous Qwen graph capacity`。把主状态设回 HBW
（`SGLANG_KUNPENG_MAMBA_STATE_DDR=0`）后，默认混合配方（8 并发、MTP 开启、KV 换入开启、Mamba 8 个 slot）下，
常驻权重、KV 换入镜像、MTP checkpoint 和主状态占用之后，池内只剩约 147 MiB。两种解决办法都已实测可行：
保持默认的 `SGLANG_KUNPENG_MAMBA_STATE_DDR=1`，主状态留在 DDR，池内剩余约 229 MiB；或者在 `config.sh` 里设置
`SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=0`（部署工具默认为 1，即留在 HBW），腾出约 330 MiB 后池内剩余约 477 MiB。
后者的代价是 MTP 验证时状态的读写改走 DDR。
