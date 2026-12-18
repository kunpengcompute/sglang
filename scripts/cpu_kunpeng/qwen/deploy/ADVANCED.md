# 920F 配置、资源与增量调试

只想跑通一次，请按 [README](README.md) 操作。本手册列的是部署默认值、代码约束与定位方法。容量单位为 MiB，实际驻留量和服务性能需要在目标节点核验。

## 配置从哪里读

```text
config/
├── config.paths.sh
├── config.single.common.sh
├── config.pd.common.sh
└── model/
    ├── config.qwen38_27b.single.sh
    ├── config.qwen38_27b.pd.sh
    └── config.qwen4_35a3b.single.sh
```

单机和 PD 都从 [run.sh](run.sh) 进入。启动脚本与 [PD 节点检查和 Router](tools/pd_cluster.py) 共用 [deployment_defaults.sh](tools/deployment_defaults.sh) 里的 `qwen_load_config`。加载顺序如下，后读文件的显式赋值覆盖前面同名的值。

1. `qwen_apply_defaults` 设置内部默认值。
2. `config.paths.sh` 设置站点路径和本机通用选项。
3. `config.single.common.sh` 或 `config.pd.common.sh` 设置部署模式。
4. `config/model/config.*.sh` 设置模型参数。PD 还会把模型文件里 P、D 各自的配置写入对应子节点，连同实际地址、角色和 PP 编号一起使用。
5. 最后补齐 Draft 路径和控制器 Python。单机和 PD 子节点调用 `qwen_resolve_node`，按实际角色确定请求槽数、通信窗口、split 预算和 KV 镜像策略。PD 控制器跳过节点资源解析。

| 需要改什么 | 文件 |
|---|---|
| 换机器、权重、Python、工具链、输出位置 | [config.paths.sh](config/config.paths.sh) |
| 单机端口、SHM、测试长度、公共调度、频率和大页覆盖项 | [config.single.common.sh](config/config.single.common.sh) |
| PD 节点、网络、Router、频率和大页覆盖项 | [config.pd.common.sh](config/config.pd.common.sh) |
| 容量、图、MTP、KV 策略、指定版本 | [Qwen3.8 单机](config/model/config.qwen38_27b.single.sh)、[Qwen3.8 PD](config/model/config.qwen38_27b.pd.sh)、[Qwen4 单机](config/model/config.qwen4_35a3b.single.sh) |

例如 `KUPL_EXECUTOR_COUNT` 默认为 32。只为一个模型改值，在该模型文件直接赋值，如 `export KUPL_EXECUTOR_COUNT=28`。写成 `export KUPL_EXECUTOR_COUNT="${KUPL_EXECUTOR_COUNT:-28}"` 只会补空值，已有的 32 会保留。调整线程数量还需核对绑核方案。启动时会先清除终端继承的 `SGLANG_*`、`QWEN_*`、`KUPL_*`、`KUTACC_*` 变量，避免带入其他服务的设置。

部署根目录的五个配置转发文件已移除。请把启动命令的 `CFG` 改为上表中对应的模型文件。需要独立维护配置时，复制整个 `config/`，保留目录层次。更新工具后先执行 `bash run.sh update "$CFG"` 或 `deploy`，单独 `start` 会用已选版本中冻结的脚本。回退到旧启动器时使用该版本的配套配置。

新模型若沿用相同部署方式，可复制一份 `config/model/config.<模型名>.single.sh`，独立设置权重、`DEPLOYMENTS_ROOT`、并行参数与容量。文件名保留 `.single.sh` 或 `.pd.sh` 后缀。不同架构的加载器、量化和后端仍需各自验证。

<a id="paths"></a>
## 1. 机器路径与运行库

所有路径建议用绝对路径。源码和输出分开，运行时保留原始解释器、SDK 及模型目录。`$HOME` 和 `id -un` 在运行账号下求值。

| 参数 | 核对方法和用途 |
|---|---|
| `QWEN4_35A3B_MODEL_PATH` | 目录内应有 `config.json`、分词器、目标与 Draft 权重及 ModelSlim 量化描述。默认在 `/data-hdd/eapp/<用户名>/models/` 下 |
| `QWEN38_27B_MODEL_PATH` | 默认位于 `$HOME/workspaces_inference/data/models/`，覆盖主模型和默认 Draft |
| `DEPLOYMENTS_BASE` | 同一模型在此保留构建缓存，单机和 PD 的发布、实例、日志分别存放。PD 各节点须看见相同绝对路径 |
| `SGLANG_SOURCE` | 从源码入口位置推导。运行时再指向选中版本内的 `release/app/sglang` |
| `PYTHON` | 服务解释器。检查 `"$PYTHON" -c 'import torch; print(torch.__version__)'`，并备好当前 SGLang 的依赖 |
| `CLIENT_PYTHON` | 部署、状态和压测脚本使用标准库。PD 控制器默认沿用此值 |
| `BISHENG_ROOT`、`CC`、`CXX` | 包含 `bin/clang`、`bin/clang++` 的目录。`BUILD_JOBS=16` 仅控制编译并行度 |
| `COMPILER_RUNTIME_LIB` | 通常为 `$BISHENG_ROOT/lib`，应能找到所需的 `libomp.so`。换机先核对符号链接目标 |
| `KUTACC_PREFIX` | 同一构建的 `include/kutacc.h` 和 `lib/libkutacc.so`。Qwen4 使用 `KUTACC_FEATURE_SPARSE_QK_16X256`，只换头文件无法提供实现 |
| `KUPL_PREFIX` | 包含通信和线程库头文件及 `lib/libkupl.so`。需配合站点 SLS 和驱动环境 |
| `TL_ROOT` | Qwen3.8 默认在验证阶段加载 `build/libtilelang_module.so`、`build/tvm/libtvm.so` 及 TVM Python 包。Qwen4 默认关闭该路径 |
| `EXTRA_LIBRARY_PATH` | 追加站点运行库搜索路径，多项用冒号分隔。优先查清缺失的具体依赖 |
| `PERF_TUNE` | 含 `root_proxy` 和大页、调频、驱动辅助脚本。`SGLANG_KUNPENG_NOROOT_PROXY_PATH` 由该路径派生 |

首次发布前的 `check` 检查主要路径、CMake 可用性和 Qwen4 头文件标记。它不会读遍权重分片。打包后可单独检查单机运行库。

```bash
bash run.sh deps "$CFG"
bash run.sh verify "$CFG"
bash run.sh check "$CFG"
```

`deps` 用 `ldd` 查看 Python、Torch、sgl_kernel、KuPL、KuTACC 和所需 TileLang 的动态库依赖。`verify` 核对应用清单、运行库身份和导入位置。单机 `check` 还检查副本、拓扑和容量。若现场库不一致，先查 `DEPENDENCIES.json` 和 `RUNTIME_CHECK.json`。

<a id="tilelang"></a>
### 配套库与 Qwen3.8 的 TileLang

- [KuPL](https://atomgit.com/kunpengcompute/kupl) 使用 `sglang_830` 分支的 `07c66678448819faae8c06a8eaf66d32145d8926`（1.26.2.0）。毕昇环境为 HPCKit 26.0.RC1。
- Qwen3.8 默认启用 KV-major，KuTACC 需提供 `kutacc_prefill_kv_major_workspace_bytes` 和 `kutacc_prefill_kv_major_bf16`。若仅用 Qwen3.8 配合旧版 SDK，可在模型配置中设置 `SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR=0` 和 `KUTACC_FLASH_QUERY_ROWS=128` 后重新构建验证。Qwen4 仍需配套稀疏 QK 实现。
- [Kunpeng TileLang](https://gitcode.com/gfdskl/tilelang-kunpeng) 使用 `sve_instruction` 分支的 `8535e4c0d1f0e38e05488a6a78937bda75455ec3`。旧版 `sve_instruction_1116` 缺少 `gdn_prefill` 需要的 `T.sve.dot` 和 `T.sve.fma`。Python 环境需含 Cython、ml_dtypes 和 tornado。
- `run.sh build` 只编译 sgl_kernel。Qwen4 默认关闭 TileLang，可跳过下面步骤。Qwen3.8 已有匹配环境也可跳过。

以下示例假定已在部署目录选好 `CFG`，使用新的 `TL_ROOT` 和可登记 SDK 的专用 Python 环境。单独 `source` 默认配置脚本只定义函数，手动准备依赖时还要调用 `qwen_load_config`。离线集群先在联网环境准备含子模块的对应源码，再到获分配的计算节点加载配置，从 `mkdir` 开始编译。

```bash
export DEPLOY_TOOLS="$PWD"
source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
qwen_load_config "$CFG"

git clone --recursive --branch sve_instruction https://gitcode.com/gfdskl/tilelang-kunpeng "$TL_ROOT"
git -C "$TL_ROOT" checkout 8535e4c0d1f0e38e05488a6a78937bda75455ec3
git -C "$TL_ROOT" submodule update --init --recursive
mkdir -p "$TL_ROOT/build"
cat > "$TL_ROOT/build/config.cmake" <<'EOF'
set(USE_LLVM OFF)
set(USE_CUDA OFF)
set(USE_ROCM OFF)
set(USE_ASCEND OFF)
set(USE_GTEST OFF)
set(USE_LIBBACKTRACE OFF)
EOF
cmake -S "$TL_ROOT" -B "$TL_ROOT/build" -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX"
cmake --build "$TL_ROOT/build" --target tilelang_module --parallel 32
"$PYTHON" -c 'import site,os; from pathlib import Path; Path(site.getsitepackages()[0], "tilelang_kunpeng.pth").write_text(os.environ["TL_ROOT"]+"\n")'
```

最后一行将 SDK 登记到所选解释器，供各 NUMA 副本导入。启用 `SGLANG_KUNPENG_GDN_VERIFY_TILELANG=1` 时，打包和启动都会检查 TileLang、TVM 和 SVE 接口。预编译沿用上游 `target="pto"` 入口，建议将 `TILELANG_CACHE_DIR` 放在节点本地可写目录，避免跨节点文件锁等待。

<a id="resources"></a>
## 2. 核表、资源和容量

### 2.1 每个 rank 的 HBW 预算

四种配置均使用每 rank 4000 MiB 的主预算。KuPL 的共享窗口计入总量，剩余部分供权重、状态、工作区和图池使用。表中图池上限包含在私有池内。

| 模式 | SHM | 私有池 | 图池上限 | 大块 packed KV 工作区 | KV 换入 |
|---|---:|---:|---:|---|---|
| Qwen3.8 单机 | 256 | 3744 | 174 | DDR | 开 |
| Qwen3.8 PD Prefill | 384 | 3616 | 384 | HBW | 关 |
| Qwen3.8 PD Decode | 128 | 3872 | 174 | DDR | 开 |
| Qwen4 单机 | 256 | 3744 | 0，按剩余量 | QSA 自有临时区 | 关 |

当前 `split` 配方沿用 `SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB=4000` 表示每 rank **含 SHM 的总预算**。单机混合与独立 P 取 `SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB`，独立 D 取 `SGLANG_KUNPENG_DECODE_SHM_SIZE_MB`。通信模块和大页预算使用同一个角色的值。每个 rank 只用一份窗口，`KunpengHBWPool` 会扣掉实际窗口大小。不要先扣 SHM 再把余量填回总预算。

旧外部配置按下表迁移。同一功能同时填写新旧名称时，优先使用新名称。

| 原入口 | 当前配置入口 |
|---|---|
| `SHM_MIB`、`PD_PREFILL_SHARED_HBW_SHM_MIB` | `SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB` |
| `PD_DECODE_SHARED_HBW_SHM_MIB` | `SGLANG_KUNPENG_DECODE_SHM_SIZE_MB` |
| 单机 `QWEN_KV_SWAP` | `SGLANG_KUNPENG_SWAP_KV_IN` |
| `PD_PREFILL_KV_SWAP`、`PD_DECODE_KV_SWAP` 或 `PD_*_SWAP_KV_IN` | `PREFILL_SWAP_KV_IN`、`DECODE_SWAP_KV_IN`，按角色转为公共 `SGLANG_KUNPENG_SWAP_KV_IN` |
| 单机 `QWEN_PACKED_KV_HBW`、旧 `SGLANG_KUNPENG_QWEN_PREFILL_WORKSPACE_HBM` | `SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW` |
| `PD_PREFILL_PACKED_KV_HBW`、`PD_DECODE_PACKED_KV_HBW` 或 `PD_*_PREFILL_WORKSPACE_HBM` | `PD_PREFILL_QWEN_PACKED_KV_HBW`、`PD_DECODE_QWEN_PACKED_KV_HBW`，按角色选取同一个 packed KV 参数 |
| `SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBM` | `SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW` |
| `PD_*_GQA_DOUBLE_PAIR` | `PD_*_QWEN_GQA_DOUBLE_PAIR`，仅用于 Qwen GQA 的 Target 双缓冲 |

表中的 `*` 代表 `PREFILL` 或 `DECODE`。Qwen3.8 的 Target 双缓冲和 Draft 镜像复用默认跟随公共换入开关，Draft 驻留 V2 默认跟随镜像复用。允许单独关闭。比如只在独立 D 关闭 Draft 复用，在 PD 模型文件设置 `export PD_DECODE_QWEN_DRAFT_MIRROR_REUSE=0`，V2 随之关闭，Target 保持原配置。独立 P 和 Qwen4 保持关闭 KV 换入，所有角色都关闭异步换出。

[resources.py](tools/resources.py) 的 `budget()` 单独计算两个显式窗口及三个内部同步窗口的大页开销。按上述偶数 MiB 默认值，每个 HBW NUMA 需要 2005 个 2 MiB 大页。

```text
私有池 MiB = 4000 - SHM MiB
要求的大页数 = ceil(私有池 MiB / 2) + ceil(SHM MiB / 2) + 5
默认每个 HBW NUMA 的大页总量 = 4010 MiB
```

`HBM_HUGEPAGE_MODE=ensure` 在不足时尝试补齐，`check` 只使用已有空闲大页。`HBM_HUGEPAGE_MB_PER_NODE=auto` 按公式预留。大页够用仍可能遇到私有池内部分配失败，继续看图、镜像和状态的实际用量。

### 2.2 DDR、共享存储与临时区

| 占用 | Qwen3.8 | Qwen4 |
|---|---|---|
| 持久 KV | DDR 留存完整历史。开启 `SGLANG_KUNPENG_SWAP_KV_IN` 后，Target 在 HBW 轮换两对缓冲，Draft 复用镜像，异步换出关闭 | 主 KV 每 4 个 rank 共享一份 DDR 存储，索引每 8 个 rank 共享。Target、Draft 分别管理自己的池 |
| Prefill 临时量 | 大块 packed KV 选 DDR 时仍会打包。单机和独立 P 的小工作区默认在 HBW。大块设为 HBW 时，小工作区也使用 HBW | `SGLANG_KUNPENG_SWAP_KV_IN=0`，由 QSA 按输入形状选择索引、V 快照和打分工作区 |
| GDN 和 MTP | 单机默认 `SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1` | 设置为 0，将验证检查点放在 DDR。持久状态和验证快照的生命周期分开 |
| 图 | `SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB` 限制可用图池。复用已有图资源管理 | 上限 0 表示按剩余容量决定。`SGLANG_KUNPENG_GRAPH_CACHE_SIZE` 计图条目，不能按条目数乘图池大小 |
| NUMA 副本 | 两个模型都在打包时准备每个 rank 使用的运行文件 | 副本落在部署目录，服务进程启动后才分配模型前向使用的 HBW |

### 2.3 单请求和并发上限

| 参数 | Qwen3.8 单机 | Qwen3.8 P / D | Qwen4 单机 |
|---|---:|---:|---:|
| `CONTEXT_LENGTH` | 263168 | 263168 / 263168 | 17536 |
| `MAX_TOTAL_TOKENS` | 358400 | 524544 / 358400 | 141312 |
| `MAX_RUNNING_REQUESTS` | 8 | 32 / 8 | 8 |

`CONTEXT_LENGTH` 管单条请求，`MAX_TOTAL_TOKENS` 管实例内所有活跃请求的 token 池。`MAX_RUNNING_REQUESTS` 只限制同时运行的请求数。PD 的后两项在文件中带 `PD_PREFILL_` 或 `PD_DECODE_` 前缀。`SGLANG_KUNPENG_MAX_SEQ_NUM` 默认取本角色的 `MAX_RUNNING_REQUESTS`。Qwen4 的 PLE 和 HC 请求槽随最终并发上限同步，部署时无需再填 `SGLANG_KUNPENG_MAX_REQS`。

Qwen4 默认 16k/1k 占 17408 个 token，单条还余 128 个位置。8 条共 139264 个 token，仍需考虑分页、调度、推测和其他保留槽。改客户端输入长度前先核对三项服务上限。128k 请求超出本配方。

### 2.4 启动和结束时的资源操作

1. `start.py` 获取本部署当前主机的实例锁，校验已发布代码、依赖、核表和镜像。默认 16 个 CPU NUMA，每个 38 核，CPU 编号 0–607，对应 HBW 节点 16–31。
2. `Resources.prepare()` 检查可见的已有服务并获取资源锁。默认通过授权代理调用 `sgl_reload_sdma.sh`、`sgl_reload_zcopy.sh`、`sgl_hugepage_perm.sh`、`sdma_threshold.sh`，并检查 `/dev/zdax`。这要求整机归属明确。
3. 按策略检查或准备大页，再处理频率。`CPU_FREQ_MODE=apply` 目标 2000 MHz、允许偏差 20 MHz，当前站点恢复值为 1550 MHz。`keep` 保持原频率。换机先核对三项数值。
4. `launch.py` 按 rank 选择镜像和 CPU 集。计算核表以 `rank × 38` 为起点，默认调用线程偏移 17，31 个工作线程使用 1–15、21–36。`CPU_REMAP_SAME_NUMA=0` 保持原核表。
5. 启动请求完成后记录频率和图预热信息。单机看到 `READY` 后可正式请求。PD 还要等待 Router 和 P→D 传输验证。
6. 正常停止时由管理进程结束自有进程组、清理自有共享资源并记录恢复情况。`CPU_FREQ_MODE=keep` 和 `HBM_HUGEPAGE_MODE=check` 只影响对应步骤，驱动初始化仍按站点协议执行。

<a id="options"></a>
## 3. 框架和算子开关

### 3.1 框架与调度

| 配置 | 行为 |
|---|---|
| `QWEN_PREFIX_CACHE=0` | 单机和 PD 共用默认值。启动参数固定带 `--disable-radix-cache`，仍保存当前请求的历史 KV。改成 1 会提示尚未开放 |
| `SGLANG_ENABLE_GRAPH_CAPTURE=1` | 启用显式计算图。`SGLANG_ENABLE_GRAPH_PROFILE=0` 关闭图采集，正式测速保持该值 |
| `SGLANG_KUNPENG_GRAPH_CACHE_SIZE` | Qwen3.8 默认 40，Qwen4 默认 192。调大之前先确认图键数量与复用情况 |
| `PREFILL_GRAPH_WARMUP_TOKENS` | Qwen3.8 默认 `64,128,256,512,1024,2048,4096`，按配置做两遍单请求预热。Qwen4 默认空串，跳过这一组额外请求 |
| `SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS` | 单机有 Decode 等待时，每 N 个 Prefill 批次让出一次。Qwen4 默认 2，Qwen3.8 默认 0 关闭 |
| `SGLANG_KUNPENG_QWEN_INTERLEAVE_FIRST_DECODE` | 首轮 Decode 优先，默认 0。启用前先把上一项设成 0。切换后批次和输出顺序可能变化 |
| `SGLANG_ENABLE_MTP`、`SGLANG_SPECULATIVE_NUM_STEPS` | Qwen3.8 可在模式内调整，PD 两侧一致。Qwen4 本版固定 1 和 3，`SGLANG_ENABLE_SPEC_V2=0` |
| `SPECULATIVE_DRAFT_MODEL_PATH` | 默认跟随 `MODEL_PATH`。框架将 `NEXTN` 规范化为 `EAGLE`，top-k 取 1，MTP3 每请求最多验证 4 行 |

### 3.2 按前向顺序查算子

下面的内部默认值用于定位代码。开关是否生效还取决于模型分支、输入形状以及实际加载的 SDK。建议先从 `service/launch_config.json` 确认最终参数。

| 阶段 | 查看哪些参数和行为 |
|---|---|
| 文本输入、Embedding | Qwen4 读取 ModelSlim 逐层描述，优先使用权重中的 `chat_template.jinja`。`SGLANG_KUNPENG_QWEN_VISION=0`。Qwen3.8 默认 1，文本请求无需图像 |
| Norm 与投影 | `SGLANG_KUNPENG_QWEN_NORM_FULL_OCCUPANCY_ROWGROUPS`、`...PARTIAL_OCCUPANCY_ROWGROUPS` 控制归一化分组。`tools/gemm_tiling.plan` 传给矩阵内核 |
| 大、小矩阵 | `KUTACC_INT8_LARGE_M_MACRO_M96`、`KUTACC_BF16_SMALL_M_FULL_K`、`KUTACC_BF16_SMALL_OUTPUT_DOT` 对应不同形状的实现选择 |
| Qwen3.8 GQA | `SGLANG_KUNPENG_QWEN_PREFILL_BACKEND=kutacc`、`KUTACC_FLASH_QUERY_ROWS=256`，配合 packed KV 工作区与短 query 读出。服务每次最多接收 4096 行 Prefill，KV 页大小 64 |
| Qwen4 QSA | `SGLANG_KUNPENG_KV_SHARE_GROUP=4`、`SGLANG_KUNPENG_INDEXER_SHARE_GROUP=8`，索引 K 为 BF16。`SGLANG_KUNPENG_QWEN4_PREFILL_READ_SNAPSHOT=1` 允许复用 V 和索引 K 的临时快照 |
| QSA 内核 | `qwen4/qsa.py` 要求捕获中、行数超过 128 且 SME 暂存不超过 32 MiB 才启用该快照。KuTACC 负责稀疏 QK 打分，SGLang 处理槽映射、归一化和 V 累加 |
| GDN | `SGLANG_KUNPENG_GDN_PREFILL_TILELANG=0`。Qwen3.8 验证默认走 TileLang，Qwen4 验证默认用原生融合实现。检查点放置由独立资源参数控制 |
| FFN / MoE | Qwen3.8 单机 `EP_SIZE=1`。Qwen4 `EP_SIZE=16`，与 TP16 共用 16 个进程，冗余专家数固定 0 |
| 通信 | `KUPL_EXECUTOR_COUNT=32`、`KUPL_SHM_TYPE=sls`、`KUPL_SHM_ON_PACKAGE=y`、`KUPL_SHM_ENABLE_HUGEPAGE=y`。容量从单机或 PD 模式派生 |
| LM Head 与 Draft | Draft 复用配套权重和推测解码接口。Qwen4 按实际接受行数选图，检查各请求的真实提交长度 |

### 3.3 调整 Qwen4 五档图

在 `config/model/config.qwen4_35a3b.single.sh` 中设置。首次进入 Draft Extend 时捕获所列档位，后续取能容纳本批实际行数的最小档。填充行不提交状态。

```bash
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS="4,8,16,24,32"
```

档位须严格递增，末档至少覆盖 `4 × MAX_RUNNING_REQUESTS`，且不能超过 32。八并发时末档需要 32。空串关闭这组固定档位。保持 `SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD=0`。单独的 Prefill 预热遵循另一套规则，需要启用二次幂填充并选择已配置的桶。

<a id="versions"></a>
## 4. 哪些操作产生新版本

以 Qwen4 为例，默认根目录如下。Qwen3.8 使用 `qwen38_27b/single` 或 `qwen38_27b/pd`，同一模型的两种模式共用构建缓存。

```text
$HOME/qwen_deployments/qwen4_35a3b/
├── build_cache/                 CMake 对象、安装产物、构建记录
└── single/
    ├── current.json             下一次普通 start 使用的版本
    ├── KERNEL_BUILD.json        最近一次本地构建记录
    ├── releases/<版本名>/
    │   ├── PACKAGE.json         发布结果和内容摘要
    │   ├── release/             应用、工具、配置快照及运行库约束
    │   ├── numa_images/         rank0 至 rank15 副本
    │   └── logs/pack/           准备副本的日志
    ├── instances/<实例名>/      状态和本次使用的配置
    └── logs/                    控制、构建和服务日志
```

部署目录只保留 `run.sh` 作为命令入口。已有自动化脚本可改用以下命令，配置路径和附加选项保持原顺序。

```bash
bash run.sh build "$CFG"
bash run.sh pack "$CFG"
```

| 操作 | 编译与版本行为 |
|---|---|
| `start` | 只启动选中的包。每次新启动创建独立实例和日志 |
| `build` | 只准备原生编译产物，保留 CMake 缓存，不切换发布指针 |
| `pack` | 使用匹配的构建记录显式创建一版。需要完整重做镜像时使用 |
| `update` | 只更新版本。首次自动构建，以后比较应用和工具内容、原生输入及构建信息。仅改用户配置或文档时复用当前版本 |
| `deploy` | 执行 `update` 后直接启动刚选中的版本。需先停止占用该节点的服务 |
| `status`、`stop` | 查运行实例。切换默认发布版本后仍能定位老进程 |

**改 Python** 后执行 `update`，包含 `python/sglang` 和 `sgl-kernel/python/sgl_kernel` 包装层。原生输入相同则复用上一版动态库，未变化的文件可用硬链接复用。修改运行脚本或 `tools/` 里的执行文件也要更新。

**改 C++、头文件或 CPU CMake 输入** 后执行 `update`。构建器计算受跟踪输入的摘要，再由 CMake 根据依赖重编、重链。记录中的 `changed_native_inputs` 是变化的输入，实际编译单元看 `build.log`。

**换 KuTACC、KuPL、编译器、Python ABI、编译选项或搬动源码** 时，先安装配套库，再换新的 `BUILD_CACHE_DIR`，执行 `build`、`pack`、`check`。`build --full` 的正确写法为 `bash run.sh build "$CFG" --full`，只用于相同工具链下清理重编。改 KuTACC 源码后需单独构建安装 KuTACC。

**发布失败** 时，原有 `current.json` 保持不变。执行 `update` 可以重试。未完成目录和构建日志保留以便定位。发布成功仅说明打包和副本准备完成，服务能否进入 `READY` 仍由启动验证决定。

**启动历史版本** 时，在模型配置中把 `RELEASE_ID=""` 改成 `releases/` 下已有的完整版本名，执行 `start`。它仍读取当前外部配置，请确认与历史版本兼容。恢复默认前清空 `RELEASE_ID`。不需要修改 `current.json` 或复制目录，指定版本期间不可发布。

发布包内的模型代码和原生库按清单校验。`numa_images` 含部分运行库副本和绝对路径链接。不要原地修改、移动或单独分发镜像目录。更换物理机器后请从源码和匹配环境重新准备。

<a id="pd"></a>
## 5. Qwen3.8 的 4P + 1D

先在 `config/config.pd.common.sh` 把示例主机替换成已分配的五台机器。`PD_NODE_HOSTS` 前四台按顺序组成一个 TP16 × PP4 的 Prefill 实例，最后一台为 TP16 × PP1 Decode。`PD_PREFILL_LAYER_PARTITION=19,16,16,13` 合计 64 层。

- `PD_ADVERTISE_HOSTS` 为空时沿用主机名。跨机通信地址和节点顺序必须对应，五节点应能访问同一套部署文件和配置。
- 控制器通过 SSH 非交互登录，严格校验主机密钥。核对 `PD_IB_DEVICE` 和 `PD_NET_INTERFACE`。P 和 D 的状态交接使用 Mooncake。
- Router 默认放首个 P 节点，使用 `PD_ROUTER_CPUS=586,607`。默认请求端口 30000，指标端口 30010。核对后端 31086、派生端口 41086、分布式端口 29986 和 bootstrap 9001。
- 在分配到的完整计算节点构建。`plan` 只显示本地拓扑。已发布后的 PD `check` 会访问五台节点和 Router 所在机器，检查副本可见性、解释器、运行库及通信环境。

```bash
CFG=config/model/config.qwen38_27b.pd.sh
bash run.sh plan "$CFG" &&
bash run.sh update "$CFG" &&
bash run.sh check "$CFG" &&
bash run.sh start "$CFG"
```

控制器在 `pd/cluster/runs/<运行名>/PLAN.json` 记录统一的发布版本、分层、启动参数和节点配置。P 和 D 就绪后由 Router 完成真实请求及状态交接。集群 `READY` 后向 Router 发请求。另开终端使用相同配置执行 `status` 和 `stop`。上轮清理未确认时先查控制器状态，保留原始运行目录。

<a id="logs"></a>
## 6. 服务中断和日志定位

先从源码目录用相同的模型配置执行 `bash run.sh status "$CFG"`。单机默认按当前主机和端口定位，PD 按集群目录定位。改端口前最好先停旧服务，已改端口时可用 `bash run.sh status "$CFG" --instance "$INSTANCE_ID"` 查原单机实例。

| 位置，相对 `DEPLOY_DIR` | 要看的信息 |
|---|---|
| `logs/build/<时间>/` | `configure.log`、`build.log`、`install.log`。若跳过编译，查 `KERNEL_BUILD.json` |
| `releases/<版本名>/logs/pack/numa_images.log` | 创建或复用镜像时失败的 rank、库和路径 |
| `instances/<实例名>/STATE.json` | `phase`、`release_id`、主机、端口、错误、清理结果 |
| `instances/<实例名>/config/`、`environment.json`、`service/launch_config.json` | 三份配置快照、导出的环境、最终 SGLang 启动参数 |
| `logs/instances/<实例名>/` | `launcher.log`、`rank0.log`、权限及大页日志，必要时对照其他 rank |
| `instances/<实例名>/FIRST_REQUEST.json` | 单机启动请求是否有输出。额外 Prefill 预热记录见 `PREFILL_GRAPH_WARMUP.json` |
| `instances/<实例名>/benchmarks/<时间>/SUMMARY.json` | 预热和正式两轮分别记录 TTFT、TPOT、吞吐、MTP 接受率和新捕获情况 |

断开终端时，管理进程可能仍在运行。`stop` 发送停止请求，等待单机 `cleanup=confirmed` 或 PD 集群确认退出。若进程已异常消失，先核对本作业的进程、共享资源和大页恢复记录。保留现场，不直接删除锁、共享窗口或其他实例文件。

`bash run.sh prune "$CFG"` 只预览可清理的已结束日志。只有添加 `--apply` 才删除符合策略的日志。默认按组保留 7 天内最近 5 次记录的日志，当前、活动或清理未确认的实例受额外保护。版本、构建缓存和实例状态需单独管理，工具不会自动删除历史发布。
