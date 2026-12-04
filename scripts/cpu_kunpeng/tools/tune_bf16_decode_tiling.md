# bf16 decode GEMM tiling 寻优工具

[tune_bf16_decode_tiling.py](tune_bf16_decode_tiling.py) 针对 Kunpeng 上的
`bf16_packed_gemm_kunpeng`（decode 阶段的主要耗时算子），枚举 32 个计算线程下
所有合法的 `(tile_n, tile_k)` 切法，逐个做**冷缓存**计时，输出可直接被运行时消费的
tiling plan CSV。

## 1. 背景：tiling 是怎么生效的

- `bf16_gemm_pack_kunpeng` 在权重加载时按 `(tile_n, tile_k)` 把权重重排成 SME
  布局，此后 GEMM 必须用同一组 tiling 读取 —— **一份 packed 权重只对应一种 tiling**；
- 运行时通过 `GEMM_TILING_PLAN_FILE` 指定的 CSV 查表（key 只有 `(N, K)`，M 不参与），
  没命中则回退 `compute_default_tiling(n, k, threads)`；
- CSV 每行格式：`is_prefill,gemm_type,n,k,tile_n,tile_k`；进程只加载与自身 stage
  匹配的行。stage 优先取 `GEMM_TILING_STAGE`（`0`=decode，`1`=prefill），未设置时
  回退 `IS_PREFILL`。因此 **prefill 与 decode 的最优 tiling 只能在两个进程里分别生效**
  （单进程混跑时两者共用同一份权重布局）。

## 2. 前置条件

1. `sgl-kernel` 需包含本次新增的两个 benchmark-only 算子（见提交
   `tuning: decode tiling sweep for bf16_packed_gemm_kunpeng`）：
   - `bf16_packed_gemm_tiled_kunpeng`：显式传入 tiling，供扫描使用；
   - `cache_flush_kunpeng`：在 KuPL 线程池内做 L2/L3 冲刷。
   编译：`cd sgl-kernel && pip install -v ./ --no-build-isolation --no-deps`
2. KuPL 环境变量（脚本会在 import torch 之前自行设置默认值，可被外部覆盖）：
   `KUPL_EXECUTOR_BACKEND=pthread`、`KUPL_EXECUTOR_COUNT=33`、`KUTACC_ASYNC_LAUNCH=1`。
3. 如需 `--hbw`：HBM 节点（`cpu_node + 16`）有足够的 2MiB 大页；
   脚本会自动设置 `SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP=1` 并在申请后通过
   `/proc/self/numa_maps` 校验落点。

## 3. 用法

```bash
# 与线上一致：绑 NUMA 节点、用同一批核、权重放 HBW
numactl -N 0 -m 0 python scripts/cpu_kunpeng/tools/tune_bf16_decode_tiling.py \
    --model-path /path/to/Qwen3-0.6B-GPTQ-Int8 \
    --ms 1,2,4,8,16 \
    --cpus 33 --cpu-set 0-16,21-36 \
    --hbw --iters 40 \
    --out gemm_tiling_decode.csv
```

也可以不依赖 checkpoint，直接给形状：

```bash
--shapes "1,4096,1024;1,1024,2048;1,6144,1024;1,1024,3072"
```

主要参数：

| 参数 | 说明 |
|---|---|
| `--model-path` / `--shapes` | 形状来源（二选一，互斥） |
| `--tp-size` | 按一个 rank 切分 N/K（默认 1） |
| `--ms` | 参与打分的 decode batch 列表，按中位数求和后排名 |
| `--cpus` | KuPL executor 数 = 绑核数（默认读 `KUPL_EXECUTOR_COUNT`，否则 33） |
| `--workers` | GEMM 任务数（默认 = executor 数 - 1 个 async launcher = 32） |
| `--cpu-set` | 精确绑核，如 `0-16,21-36`（复刻线上 scheduler affinity） |
| `--threads` | torch 线程数（仅 reference 与 flush 回退路径使用） |
| `--align` / `--min-tile-n` | 候选约束（默认 4 对齐、`tile_n >= 32`） |
| `--iters` / `--warmup` | 每个候选的计时/预热次数 |
| `--flush-mb` | 冲刷缓冲大小（默认 10 MiB/线程，kutacc `CacheFlush` 的约定） |
| `--prefill-m` | 估算 K 切在 prefill 下临时区大小的 chunk 大小（默认 4096） |
| `--hbw` / `--hbw-pool-mb` | 权重放 HBW 池（池大小默认按最大 shape 自动算） |
| `--skip-names` | 跳过的形状名（如 `lm_head`） |

## 4. 方法学（为什么这样测）

- **候选集合**：与运行时 `compute_default_tiling` 完全相同的约束——
  `N % tile_n == 0`、`K % tile_k == 0`、`tile_n >= min_tile_n`、对齐，且
  `(N/tile_n) * (K/tile_k) == workers`。即"32 核的所有合法切法"。
- **排除 L2/L3 影响**：每次计时前用 `cache_flush_kunpeng` 读一遍
  `10 MiB × 线程数` 的缓冲。关键点：flush 与 GEMM 跑在**同一个 KuPL 线程池**，
  否则用 torch/OMP 冲刷会把 KuPL worker 挤掉，唤醒延迟会混进下一次计时
  （曾观察到每次调用虚高 ~100us）。
- **权重位置**：`--hbw` 与否会改变排名（HBW 下 K 切普遍更优，DDR 下 full-K 更优），
  **必须与线上权重位置一致**。
- **计时**：每个候选先 warmup，再对每次调用"flush → 计时"，取中位数；
  对 `--ms` 里每个 M 各测一遍后求和排名。
- **正确性**：与 `torch.mm`（逐列反量化后的 logical weight）对比，误差过大的候选
  标记 SKIP。

## 5. 输出怎么看

```
tile_n   tile_k   split   gemm_sum       m=1      m=16  pack_sum    GB/s  rel_err
   1024      128     4x8     199.65     38.24     43.66     82.13   210.1 2.66e-03
```

- `gemm_sum` / 各 `m=` 列：**`--ms` 列表的合计/逐项**（不是单次调用时间）；
- `split`：`N 方向块数 x K 方向块数`；`blocks_in_k > 1` 即 K 切；
- `pack_sum`：A 侧打包耗时（仅供参考，不参与排名）；
- `GB/s`：按 `n*k*2 / 单次耗时` 估算的权重读取带宽，接近平台 HBM 上界说明已读满；
- `rel_err`：与 torch 参考的数值误差；
- 末尾 `best:` 是入选行，`default:` 行给出默认启发式与调优后的差距；
- K 切候选会打印 prefill 下的临时区估算（`split_k × n × m × 2`），单进程混跑时留意。

## 6. 如何应用

1. 拷到各实例可读的固定路径（建议仓库外，例如 `/root/.../tiling/gemm_tiling.csv`）；
2. 设置环境变量并重启服务：

   ```bash
   export GEMM_TILING_PLAN_FILE=/root/.../tiling/gemm_tiling.csv
   export GEMM_TILING_STAGE=0   # 0=加载 decode 行，1=加载 prefill 行；不设则回退 IS_PREFILL
   ```

   - 单进程混跑：只能选一套，`GEMM_TILING_STAGE=0` 时 prefill 也会用这套 tiling；
     用 `launch.sh native` 启动时 `env_base.sh` 会把 `IS_PREFILL` 设为 1，改用
     `GEMM_TILING_STAGE=0` 只影响 tiling，不会连带改动 MoE/HBW 等按角色分支的行为；
   - PD 分离：把 decode 段（`0,...`）和 prefill 段（`1,...`）写在同一个文件里，
     两个进程各取所需；
3. 验证日志：

   ```
   [tiling][init] IS_PREFILL=0 GEMM_TILING_STAGE=0 -> stage=decode
   [tiling][init] loading from /root/.../gemm_tiling.csv
   [tiling][init][bgemm] N=4096 K=1024 -> tile_n=1024 tile_k=128
   ```

   出现 `[tiling][new]` 表示该 shape 未命中、回退默认。

> 注意：plan 改变的是权重 pack 布局，必须走正常加载流程重新 prepack（重启即可）才生效；
> 若使用了预生成的 `kunpeng_state` 权重，需要重新生成。

## 7. 实测参考（Qwen3-0.6B-GPTQ-Int8，HBW，TP1，32 线程）

| shape | 默认启发式 | 寻优结果 | 单次 m=1 |
|---|---|---|---|
| qkv 4096×1024 | (128,1024) | **(1024,128)** | 38.2us |
| o_proj 1024×2048 | (32,2048) | **(512,128)** | 27.7us |
| gate_up 6144×1024 | (192,1024) | **(1536,128)** | 47.4us |
| down 1024×3072 | (64,1536) | **(256,384)** | 33.3us |

端到端（单进程混跑，decode plan 全局生效）：

- decode replay：12.3ms → 9.9~11.8ms（不同轮次有波动，建议多次取中位）；
- prefill：GEMM 约 +50%，整个 EXTEND 约 +3.3~4.2%，折算约 **+30ms / 1k prompt tokens**；
- 盈亏平衡约"每 1k prompt 输出 20~60 token"，正常对话场景净收益为正。

## 8. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `mmap with MAP_HUGETLB failed` | 大页没配或内存策略绑在了 DDR 节点。脚本已自动设 `SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP=1`；仍失败时检查 node+16 的 `nr_hugepages` |
| `WARN: HBW pool allocation failed` / 回退 DDR | HBM 节点空闲大页不足；按提示扩容，或去掉 `--hbw`（结果只能当方向参考） |
| 头部 `flush=... via torch` | 当前 `sgl-kernel` 不含 `cache_flush_kunpeng`，需要重新编译；torch 路径的绝对时间会虚高 |
| `RuntimeError: ... bf16_packed_gemm_tiled_kunpeng` | `sgl-kernel` 未包含本次提交的算子，重新编译 |
| 所有候选 `rel_err` 都很大 | 绑核数与 KuPL executor 数不一致，`kupl_parallel_for` 可能空转；用 `--cpus`/`--cpu-set` 对齐 |
| 结果轮次间差异大（>5%） | 混部环境下另一侧实例抢核/抢带宽；建议同一实例连跑 3 次取中位，A/B 时让另一侧空闲 |
