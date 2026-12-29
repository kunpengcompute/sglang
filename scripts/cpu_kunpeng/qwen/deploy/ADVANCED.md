# 920F 配置、资源与增量调试

只想跑通一次，请按 [README](README.md) 操作。本手册列的是部署默认值、代码约束与定位方法。容量单位为 MiB，实际驻留量和服务性能需要在目标节点核验。

[配置顺序](#config) · [依赖检查](#paths) · [编译 KuTACC](#kutacc-build) · [内存与核表](#resources) · [容量](#capacity) · [Qwen4 参数](#qwen4-optimized) · [Thinking](#thinking) · [图和调度](#graphs) · [版本更新](#versions) · [Qwen3.8 PD](#pd) · [日志](#logs)

<a id="config"></a>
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
5. Qwen4 TP16 调用 `qwen_tp16_kernel_defaults`，设置 `KUTACC_EXECUTION_PROFILE=qwen4_tp16` 并补齐未显式设置的内部策略。随后派生 KuPL 线程数、Draft 路径和控制器 Python。单机和 PD 子节点调用 `qwen_resolve_node`，按实际角色确定请求槽数、通信窗口、split 预算和 KV 镜像策略。PD 控制器跳过节点资源解析。

| 需要改什么 | 文件 |
|---|---|
| 换机器、权重、Python、工具链、输出位置 | [config.paths.sh](config/config.paths.sh) |
| 单机端口、SHM、测试长度、公共调度、频率和大页覆盖项 | [config.single.common.sh](config/config.single.common.sh) |
| PD 节点、网络、Router、频率和大页覆盖项 | [config.pd.common.sh](config/config.pd.common.sh) |
| 容量、图、MTP、KV 策略、指定版本 | [Qwen3.8 单机](config/model/config.qwen38_27b.single.sh)、[Qwen3.8 PD](config/model/config.qwen38_27b.pd.sh)、[Qwen4 单机](config/model/config.qwen4_35a3b.single.sh) |

启动时会清除终端继承的 `SGLANG_*`、`QWEN_*`、`KUPL_*`、`KUTACC_*` 等变量。要覆盖公共默认值，请直接修改配置文件中相应的 export。例如单机公共文件把 `SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS` 设为 0，Qwen4 模型文件随后将其设为 2。若要关闭 Qwen4 的按块穿插，请改模型文件。

在源码 deploy 目录选好 CFG 后，可以在子 shell 中查看实际合并的配置。下面只打印配置，不加载模型，也不检查节点资源或已发布包的版本。

```bash
(
  set -e
  export DEPLOY_TOOLS="$PWD"
  source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
  qwen_load_config "$CFG"
  for key in MODEL_PATH DEPLOY_DIR RELEASE_ID SERVER_HOST SERVER_PORT TP_SIZE EP_SIZE \
      CONTEXT_LENGTH MAX_TOTAL_TOKENS MAX_RUNNING_REQUESTS QWEN_PREFIX_CACHE \
      SGLANG_ENABLE_MTP SGLANG_SPECULATIVE_NUM_STEPS KUTACC_ASYNC_LAUNCH \
      KUPL_EXECUTOR_COUNT PREFILL_GRAPH_WARMUP_TOKENS; do
    printf '%s=%s\n' "$key" "${!key}"
  done
)
```

部署根目录的五个配置转发文件已移除。请把启动命令的 `CFG` 改为上表中对应的模型文件。需要独立维护配置时，复制整个 `config/`，保留目录层次。更新工具后先执行 `bash run.sh update "$CFG"` 或 `deploy`，单独 `start` 会用已选版本中冻结的脚本。回退到旧启动器时使用该版本的配套配置。

新模型若沿用相同部署方式，可复制一份 `config/model/config.<模型名>.single.sh`，独立设置权重、`DEPLOYMENTS_ROOT`、并行参数与容量。文件名保留 `.single.sh` 或 `.pd.sh` 后缀。不同架构的加载器、量化和后端仍需各自验证。

<a id="paths"></a>
## 1. 机器路径与运行库

所有路径建议用绝对路径。源码和输出分开，运行时保留原始解释器、SDK 及模型目录。`$HOME` 和 `id -un` 在运行账号下求值。

| 参数                        | 核对方法和用途                                                                                                                                                                                           |
|---------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `QWEN4_35A3B_MODEL_PATH`  | 目录内应有 `config.json`、分词器、目标与 Draft 权重、配套 chat_template.jinja 和 ModelSlim 的 quant_model_description.json。默认在 `/data-hdd/eapp/<用户名>/models/` 下                                                       |
| `QWEN38_27B_MODEL_PATH`   | 默认位于 `$HOME/workspaces_inference/data/models/`，覆盖主模型和默认 Draft                                                                                                                                     |
| `DEPLOYMENTS_BASE`        | 同一模型在此保留构建缓存，单机和 PD 的发布、实例、日志分别存放。PD 各节点须看见相同绝对路径                                                                                                                                                 |
| `SGLANG_SOURCE`           | 从源码入口位置推导。运行时再指向选中版本内的 `release/app/sglang`                                                                                                                                                       |
| `PYTHON`                  | 服务解释器。检查 `"$PYTHON" -c 'import torch; print(torch.__version__)'`，并备好当前 SGLang 的依赖                                                                                                                 |
| `CLIENT_PYTHON`           | 部署、状态和压测脚本使用标准库。PD 控制器默认沿用此值                                                                                                                                                                      |
| `BISHENG_ROOT`、`CC`、`CXX` | 包含 `bin/clang`、`bin/clang++` 的目录。`BUILD_JOBS=16` 仅控制编译并行度                                                                                                                                         |
| `COMPILER_RUNTIME_LIB`    | 通常为 `$BISHENG_ROOT/lib`，应能找到所需的 `libomp.so`。换机先核对符号链接目标                                                                                                                                           |
| `KUTACC_PREFIX`           | 同一构建的 `include/kutacc.h` 和 `lib/libkutacc.so`。Qwen4 需要 `KUTACC_FEATURE_SPARSE_QK_16X256` 及配套的 GDN SME、稀疏 PV、共享专家、HC、MoE 合并和卷积验证接口。缺失时先核对 [check_qwen4_sdk](tools/runtime_contract.py)，同步更新头文件和动态库 |
| `KUPL_PREFIX`             | 包含通信和线程库头文件及 `lib/libkupl.so`。需配合站点 SLS 和驱动环境                                                                                                                                                     |
| `TL_ROOT`                 | Qwen3.8 默认在验证阶段加载 `build/libtilelang_module.so`、`build/tvm/libtvm.so` 及 TVM Python 包。Qwen4 默认关闭该路径                                                                                                |
| `TL_UNIGEMM_PREFIX`       | 指向unigemm包路径`<prefilx>`，要求路径符合`<prefix>/include/unigemm_920f.h + <prefix>/lib/libunigemm.so`，配置后用来提高tl算子性能，若不配置则运行Debug路径                                                                         |
| `TL_PTO_THREADS`          | 可配置为`omp`或者`kupl`，用来指定线程后端                                                                                                                                                                        |
| `TL_KUPL_PREFIX`          | 如果TL使用`kupl`线程后端，需要配置`TL_KUPL_PREFIX=<hpckit>/kupl/bisheng/release`进行使能                                                                                                                           |
| `EXTRA_LIBRARY_PATH`      | 追加站点运行库搜索路径，多项用冒号分隔。优先查清缺失的具体依赖                                                                                                                                                                   |
| `PERF_TUNE`               | 含 `root_proxy` 和大页、调频、驱动辅助脚本。`SGLANG_KUNPENG_NOROOT_PROXY_PATH` 由该路径派生                                                                                                                            |

首次发布前的 `check` 检查主要路径、CMake 可用性和 Qwen4 头文件标记。它不会读遍权重分片。打包后可单独检查单机运行库。

```bash
bash run.sh deps "$CFG"
bash run.sh verify "$CFG"
bash run.sh check "$CFG"
```

`deps` 用 `ldd` 查看 Python、Torch、sgl_kernel、KuPL、KuTACC 和所需 TileLang 的动态库依赖。`verify` 核对应用清单、运行库身份和导入位置。单机 `check` 还检查副本、拓扑和容量。若现场库不一致，先查 `DEPENDENCIES.json` 和 `RUNTIME_CHECK.json`。

<a id="kutacc-build"></a>
### 从源码安装 KuTACC

在 SGLang 源码的 deploy 目录执行，先按 [README](README.md) 选择 CFG 并配置路径。示例假设 sglang 与 kutacc 是同级目录。只有 KuTACC 构建成功后才能进行依赖检查和 sgl_kernel 编译。

若已有配套 KuTACC，可直接[启动服务](README.md#start)。下方命令会自动进入 KuTACC 源码目录。选一个独立的 `KUTACC_PREFIX`，不要覆盖其他服务的库。需要节点上已有毕昇、KuPL、CMake 和对应系统依赖。

```bash
(
  set -e
  export DEPLOY_TOOLS="$PWD"
  source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
  qwen_load_config "$CFG"
  set +u
  source "$BISHENG_ROOT/env/setvars.sh"
  export KUPL_HOME="$KUPL_PREFIX"
  export CPATH="$KUPL_PREFIX/include:${CPATH:-}"
  export LIBRARY_PATH="$KUPL_PREFIX/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$KUPL_PREFIX/lib:$EXTRA_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
  cd "$SGLANG_SOURCE/../kutacc"
  "$CMAKE_BIN" -S . -B build/src -DCMAKE_BUILD_TYPE=Release -DKUTACC_BUILD_KIND=src \
      -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DKUTACC_ASYNC_LAUNCH=on \
      -DKUTACC_ENABLE_EXTRA_PREFETCH=on -DKUTACC_PARALLEL_BACKEND=kupl -DCMAKE_INSTALL_PREFIX="$KUTACC_PREFIX"
  "$CMAKE_BIN" --build build/src --parallel "$BUILD_JOBS"
  "$CMAKE_BIN" --install build/src
  ldd -r "$KUTACC_PREFIX/lib/libkutacc.so"
)
```

上述命令面向本机部署。检查 `ldd -r` 输出，确保所有依赖和符号均可解析。跨系统发布仍应执行 KuTACC 的 glibc 兼容检查。

这里的 `-DKUTACC_ASYNC_LAUNCH=on` 与运行时 `KUTACC_ASYNC_LAUNCH=1` 配套。默认 `KUPL_EXECUTOR_COUNT` 由 32 加上异步开关得到。Qwen4 异步路径会检查 33 个执行线程和提交核偏移 16。切换提交模式需匹配另一套编译产物、核表和运行配置，单独把线程数改为 32 会使启动失败。安装完成后回到 [README 第 3 节](README.md#start)。

<a id="tilelang"></a>
### 配套库与 Qwen3.8 的 TileLang

- [KuPL](https://atomgit.com/kunpengcompute/kupl) 使用 `sglang_830` 分支的 `07c66678448819faae8c06a8eaf66d32145d8926`（1.26.2.0）。毕昇环境为 HPCKit 26.0.RC1。
- Qwen3.8 默认启用 KV-major，KuTACC 需提供 `kutacc_prefill_kv_major_workspace_bytes` 和 `kutacc_prefill_kv_major_bf16`。若仅用 Qwen3.8 配合旧版 SDK，可在模型配置中设置 `SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR=0` 和 `KUTACC_FLASH_QUERY_ROWS=128` 后重新构建验证。Qwen4 仍需配套稀疏 QK 实现。
- [Kunpeng TileLang](https://gitcode.com/gfdskl/tilelang-kunpeng) 使用 `sve_instruction` 分支的 `3f7d1f030d78df8d1fc15ae29ecf654dd316aba2`。Python 环境需含 Cython、ml_dtypes 和 tornado。需要按照上文表格中描述来配置`TL_ROOT`、`TL_UNIGEMM_PREFIX`、`TL_PTO_THREADS`和`TL_KUPL_PREFIX`完成TL使能。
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

单机和 PD 的四种角色均使用每 rank 4000 MiB 的主预算。KuPL 的共享窗口计入总量，剩余部分供权重、状态、工作区和图池使用。表中图池上限包含在私有池内。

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
| 持久 KV | DDR 留存完整历史。开启 `SGLANG_KUNPENG_SWAP_KV_IN` 后，Target 在 HBW 轮换两对缓冲，Draft 复用镜像，异步换出关闭 | 主 KV 和索引各按 4 个 rank 共享 DDR 存储。Target、Draft 分别管理自己的池 |
| Prefill 临时量 | 大块 packed KV 选 DDR 时仍会打包。单机和独立 P 的小工作区默认在 HBW。大块设为 HBW 时，小工作区也使用 HBW | `SGLANG_KUNPENG_SWAP_KV_IN=0`，由 QSA 按输入形状选择索引、V 快照和打分工作区 |
| GDN 和 MTP | 单机默认 `SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1` | 默认 `SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1`。活动状态和 Conv 检查点使用 HBW，四步 SSM 验证快照及前缀历史快照使用 DDR |
| 图 | `SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB` 限制可用图池。复用已有图资源管理 | 上限 0 表示按剩余容量决定。`SGLANG_KUNPENG_GRAPH_CACHE_SIZE` 计图条目，不能按条目数乘图池大小 |
| NUMA 副本 | 两个模型都在打包时准备每个 rank 使用的运行文件 | 副本落在部署目录，服务进程启动后才分配模型前向使用的 HBW |

<a id="capacity"></a>
### 2.3 单请求和并发上限

| 参数 | Qwen3.8 单机 | Qwen3.8 P / D | Qwen4 单机 |
|---|---:|---:|---:|
| `CONTEXT_LENGTH` | 263168 | 263168 / 263168 | 1048704 |
| `MAX_TOTAL_TOKENS` | 358400 | 524544 / 358400 | 1056768 |
| `MAX_RUNNING_REQUESTS` | 8 | 32 / 8 | 8 |

`CONTEXT_LENGTH` 管单条请求，`MAX_TOTAL_TOKENS` 管实例内所有活跃请求的 token 池。`MAX_RUNNING_REQUESTS` 只限制同时运行的请求数。PD 的后两项在文件中带 `PD_PREFILL_` 或 `PD_DECODE_` 前缀。`SGLANG_KUNPENG_MAX_SEQ_NUM` 默认取本角色的 `MAX_RUNNING_REQUESTS`。Qwen4 的 PLE 和 HC 请求槽随最终并发上限同步，部署时无需再填 `SGLANG_KUNPENG_MAX_REQS`。

Qwen4 的容量按实际 token 计算，包含聊天模板、输入、思考和最终回答。以下 K 按 1024 计。两个例子分别占用服务，不可直接叠加。

| 负载 | 输入和输出合计 | 先检查哪个限制 |
|---|---:|---|
| 1023K 输入加 1K 输出，单路 | 1047552 + 1024 = 1048576 | 1M 总窗口已用满。配置多留的 128 个槽用于服务内部余量，模板要算入输入 |
| 16K 输入加 1K 输出，八路 | 8 × (16384 + 1024) = 139264 | 八路合计低于共享上限。实际可用容量还受分页、推测和其他保留槽影响 |

启动日志可能提示 `1048704` 高于模型原生上限 `1048576`。[TP 工作进程](../../../../python/sglang/srt/managers/tp_worker.py) 和[调度器](../../../../python/sglang/srt/managers/scheduler.py) 会在计算可生成长度时扣除保留槽。配置额外留出 128 个槽，业务请求的输入和输出合计仍应控制在 1048576 以内。

8 路共享一个 KV 池，无法同时容纳 8 条 1M 请求。默认池比 1M 多 8192 个槽。若只需 128K 输入加 1K 输出，可在 [Qwen4 单机配置](config/model/config.qwen4_35a3b.single.sh) 中将 `CONTEXT_LENGTH` 改为 `132224`、`MAX_TOTAL_TOKENS` 改为 `141312`，减少 KV、索引和状态池的内存占用。停止旧服务后用 `bash run.sh start "$CFG"` 重启即可。只改压测长度不会改变服务容量。

### 2.4 启动和结束时的资源操作

1. `start.py` 获取本部署当前主机的实例锁，校验已发布代码、依赖、核表和镜像。默认 16 个 CPU NUMA，每个 38 核，CPU 编号 0–607，对应 HBW 节点 16–31。
2. `Resources.prepare()` 检查可见的已有服务并获取资源锁。默认通过授权代理调用 `sgl_reload_sdma.sh`、`sgl_reload_zcopy.sh`、`sgl_hugepage_perm.sh`、`sdma_threshold.sh`，并检查 `/dev/zdax`。这要求整机归属明确。
3. 按策略检查或准备大页，再处理频率。`CPU_FREQ_MODE=apply` 目标 2000 MHz、允许偏差 20 MHz，当前站点恢复值为 1550 MHz。`keep` 保持原频率。换机先核对三项数值。
4. [launch.py](tools/launch.py) 按 rank 选择镜像和 CPU 集，以下偏移以 rank × 38 为起点。[核表](tools/compute_frequency.py) 中 Qwen4 异步提交线程用偏移 16，32 个计算线程用 1–15、17、21–36。Qwen3.8 默认异步提交线程用偏移 17，额外计算线程在 16。`CPU_REMAP_SAME_NUMA=0` 保持原核表。
5. 启动请求完成后记录频率和图预热信息。单机看到 `READY` 后可正式请求。PD 还要等待 Router 和 P→D 传输验证。
6. 正常停止时由管理进程结束自有进程组、清理自有共享资源并记录恢复情况。`CPU_FREQ_MODE=keep` 和 `HBM_HUGEPAGE_MODE=check` 只影响对应步骤，驱动初始化仍按站点协议执行。

<a id="options"></a>
## 3. 框架和算子开关

<a id="qwen4-optimized"></a>
### 3.1 Qwen4 单机开关速查

以下是 [Qwen4 模型文件](config/model/config.qwen4_35a3b.single.sh) 覆盖公共配置后的值。先区分三类设置。**固定**表示启动器或当前配套实现要求该组合。**可调**表示配置有入口，仍须满足容量和兼容条件。**派生**表示由脚本计算，通常不需要重复填写。

| 目标 | 参数和默认值 | 约束与影响 |
|---|---|---|
| 选择模型 | `SGLANG_KUNPENG_QWEN4=1`、`SGLANG_KUNPENG_QWEN_VISION=0` | 当前支持文本。打开视觉变量不能保证多模态可用 |
| 配置并行 | `DEPLOY_MODE=single`、`TP_SIZE=16`、`EP_SIZE=16`、`WORLD_SIZE=16`、`PP_SIZE=1`、`NNODES=1`、`NODE_RANK=0` | 固定。TP 和 EP 复用同一组 16 个 rank。启动器设置冗余专家数 0 |
| 模型精度和加载 | `ATTENTION_BACKEND=kunpeng_cpu`，启动器传入 `--dtype bfloat16`、`--quantization modelslim`、`--load-format safetensors` | W8A8 逐层量化信息来自权重目录。BF16 参数不能用来判断全部权重的存储精度 |
| 开启 MTP | `SGLANG_ENABLE_MTP=1`、`SGLANG_SPECULATIVE_NUM_STEPS=3`、`SGLANG_ENABLE_SPEC_V2=0` | 固定。关 MTP 或改为两步会被 [mtp_settings](tools/runtime_contract.py) 拒绝。top-k 为 1，每条请求最多验证 4 行，关闭重叠调度 |
| 选择草稿权重 | `SPECULATIVE_DRAFT_MODEL_PATH` 默认取 `MODEL_PATH` | 派生。使用同一目录内配套的 Draft，无需再下载另一份权重 |
| 调整服务规模 | `CONTEXT_LENGTH=1048704`、`MAX_TOTAL_TOKENS=1056768`、`MAX_RUNNING_REQUESTS=8` | 并发可设 1 至 8。加长输入先算[单请求与共享预算](#capacity)，再检查解码余量 |
| 主 KV 和索引 | `SGLANG_KUNPENG_KV_SHARE_GROUP=4`、`SGLANG_KUNPENG_INDEXER_SHARE_GROUP=4`、`SGLANG_KUNPENG_INDEXER_K_FP8=0` | 主 KV 固定 4。开前缀缓存时索引也须为 4。关缓存后入口还接受索引组 8。默认索引 K 为 BF16 |
| 跨请求复用 | `QWEN_PREFIX_CACHE=1` | 可调。开启时 Mamba 使用 extra_buffer，设 0 后禁用前缀树并切换到 no_buffer。关闭后重复请求不再复用已完成请求的前缀 |
| 内存换入 | `SGLANG_KUNPENG_SWAP_KV_IN=0`、`SGLANG_KUNPENG_SWAP_KV_OUT=0`、`SGLANG_KUNPENG_SWAP_INDEX_K_IN=0`、`SGLANG_KUNPENG_SWAP_INDEX_K_BLOCKWISE=0`、`SGLANG_KUNPENG_SWAP_EXPERT=0` | 保留直接读共享 DDR 的方式。Qwen4 启动器拒绝开启主 KV 换入。不要套用 Qwen3.8 的双缓冲参数 |
| 图和状态 | `SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=0`、`SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1`、`SGLANG_KUNPENG_HBW_ALLOW_DDR_FALLBACK=0` | 图池使用剩余私有预算。常规 HBW 分配失败仍报错。仅 Qwen4 EXTEND 图规划时普通池不足，可改用每 rank 复用的 CPU 工作区重试一次，最多 1 GiB。日志标记为 `Q4PrefillPool`。SHM 和 Decode 不走此回退，历史和四步 SSM 快照仍放在 DDR |
| 主机与端口 | `SERVER_HOST=0.0.0.0`、`SERVER_PORT=31086`、`DIST_PORT=29986`、`DIST_INIT_ADDR=127.0.0.1:29987` | 在单机公共配置中调整。仅限本机时改为 127.0.0.1。业务客户端只访问 HTTP 端口 |

#### 前缀保存间隔与预热长度分开设置

[launch.py](tools/launch.py) 将 `--chunked-prefill-size` 和 `--max-prefill-tokens` 设为 4096，`--page-size` 设为 64。启用前缀树后，启动器传 `--max-mamba-cache-size 640`，可覆盖 2 并发 128k/1k 或 4 并发 64k/1k 的互不相同请求并留约 20% 余量。`CONTEXT_LENGTH` 不大于 270336 时传 `--mamba-checkpoint-stride-pages 8`（每 512 个 token 一个保存边界），让较短的共同前缀也能命中；大于 270336 时（默认 1M 配置）传 `--mamba-checkpoint-stride-pages 32`（每 2048 个 token 一个保存边界），一条 1M 请求产生 512 个 checkpoint，仍能放进同一个状态池。Mamba 主状态默认在 DDR，slot 数量按 DDR 预算规划。这些由启动器设置。修改预热列表不会改变分块大小或状态保存间隔。

[Qwen4 状态池](../../../../python/sglang/srt/hardware_backend/cpu_kunpeng/qwen4/state_pool.py) 区分活动行、历史快照和 MTP 验证快照。遇到命中率异常时，先查输入 ID 是否真的共享前缀，再查是否存在可恢复的状态边界和缓存空间。命中的 token 数可从 `/generate` 响应的 `meta_info.cached_tokens` 查看。

<a id="thinking"></a>
#### Thinking 与生成长度

Qwen4 优先读取权重目录的 `chat_template.jinja`。当前配套模板在未指定时采用 high。部署通用变量 `SGLANG_QWEN_DEFAULT_THINKING=0` 供 [qwen3 推理解析器](../../../../python/sglang/srt/entrypoints/openai/serving_chat.py) 使用。[启动器](tools/launch.py) 仅在非 Qwen4 分支显式传入 `--reasoning-parser qwen3` 和 `--tool-call-parser`。Qwen4 请在聊天请求中显式选择是否思考，不要仅凭该环境变量判断输出，也不要假定思考文本一定被拆到单独字段。

以下命令在已就绪服务所在节点执行。使用默认端口和系统 Python 3，从模型列表读取实际 ID。若只监听指定网卡，需同步修改 base 中的地址。脚本只发送一次请求。将 `thinking = True` 改为 `False` 可关闭思考，同时移除强度参数。

```bash
python3 - <<'PY'
import json
from urllib.request import ProxyHandler, Request, build_opener

base = "http://127.0.0.1:31086/v1"
client = build_opener(ProxyHandler({}))
with client.open(base + "/models", timeout=10) as r:
    model = json.load(r)["data"][0]["id"]
thinking = True
options = {"enable_thinking": thinking}
if thinking:
    options["reasoning_effort"] = "high"
body = {
    "model": model,
    "messages": [{"role": "user", "content": "请计算 37 × 29。"}],
    "temperature": 0,
    "chat_template_kwargs": options,
}
req = Request(base + "/chat/completions", json.dumps(body).encode(),
              {"Content-Type": "application/json"})
with client.open(req) as r:
    print(json.load(r)["choices"][0]["message"]["content"])
PY
```

直接调用 `/generate` 并传 `input_ids` 时，调用方须先用配套 tokenizer 应用聊天模板。长回答评测可在该接口传 `"sampling_params": {"temperature": 0, "max_new_tokens": null, "ignore_eos": false}`。这样允许自然结束，仍受单请求上下文边界约束。不要把这组字段原样传给 OpenAI 聊天接口。检查 `meta_info.finish_reason.type`，区分正常停止 stop 和长度截断 length。

<a id="graphs"></a>
### 3.2 框架与调度

| 配置 | 行为 |
|---|---|
| `QWEN_PREFIX_CACHE` | Qwen3.8 默认 0，单机模型配置可开启（Mamba 状态默认放 DDR）。Qwen4 单机模型配置覆盖为 1，需要 4/4 共享组。开启时 Mamba 使用 extra_buffer |
| `SGLANG_ENABLE_GRAPH_CAPTURE=1` | 启用显式计算图。`SGLANG_ENABLE_NUMA_DUPLICATION=0` 控制运行时复制，打包阶段仍会准备 16 份运行镜像。Prefill 和 Draft 图分别由 `SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH=1` 和 `SGLANG_KUNPENG_QWEN_DRAFT_GRAPH_CAPTURE=1` 控制。`SGLANG_ENABLE_GRAPH_PROFILE=0` 关闭图采集，正式测速保持该值 |
| `SGLANG_KUNPENG_GRAPH_CACHE_SIZE` | Qwen3.8 默认 40，Qwen4 默认 192。调大之前先确认图键数量与复用情况 |
| `SGLANG_KUNPENG_EXTEND_POWER_2_PADDING` | Qwen4 默认开启，沿用公共 Prefill 向上取整。最小档由 `SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS=32` 指定。补齐行不写 KV，不延长 GDN 状态区间 |
| `PREFILL_GRAPH_WARMUP_TOKENS` | Qwen3.8 默认 `64,128,256,512,1024,2048,4096`，每档预热两遍。Qwen4 单机默认`32,64,128,256,512,1024,2048,4096`。空串跳过预热，运行时分桶配置独立生效 |
| `SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS` | 单机有 Decode 等待时，每 N 个 Prefill 批次让出一次。Qwen4 默认 2，Qwen3.8 默认 0 关闭 |
| `SGLANG_KUNPENG_QWEN_INTERLEAVE_FIRST_DECODE` | 首轮 Decode 优先，默认 0。启用前先把上一项设成 0。切换后批次和输出顺序可能变化 |
| `SGLANG_ENABLE_MTP`、`SGLANG_SPECULATIVE_NUM_STEPS` | Qwen3.8 可在模式内调整，PD 两侧一致。Qwen4 本版固定 1 和 3，`SGLANG_ENABLE_SPEC_V2=0` |
| `SPECULATIVE_DRAFT_MODEL_PATH` | 默认跟随 `MODEL_PATH`。框架将 `NEXTN` 规范化为 `EAGLE`，top-k 取 1，MTP3 每请求最多验证 4 行 |
| `SGLANG_Q4_IDLE_GEN2=1` | Qwen4 在满足条件的空闲期执行 Python 二代垃圾回收，减少繁忙阶段的同步停顿风险 |

#### 三种容易混淆的预热

1. **启动探活**。单机管理器先用 16 个输出 token 检查服务能否生成，结果保存在 FIRST_REQUEST.json。框架传入的 `--skip-server-warmup` 只跳过框架自身的默认预热。
2. **Prefill 图预热**。由 [prefill_warmup.py](tools/prefill_warmup.py) 在 READY 前执行。Qwen4 默认预热八个二次幂档位及各档少一行的补齐图。启用前缀树时重放 4096、4095 和 3071，验证 2048 命中及相应的尾段图。预热结束后清空前缀树，核对 `PREFILL_GRAPH_WARMUP.json` 的 `complete`、`requests` 和清缓存回执。Draft Extend 的五档图见下文。
3. **客户端压测热身**。显式执行 `bash run.sh bench "$CFG"` 后，[bench.py](tools/bench.py) 才读取单机公共文件的 `BENCH_INPUT_TOKENS=16384`、`BENCH_OUTPUT_TOKENS=1024`、`BENCH_CONCURRENCY=1` 和 `BENCH_WARMUP_TOKENS=16`。热身与正式结果分开记录。内置合成文本只用于检查服务和压测流程。评估真实业务要另用业务输入并报告命中情况。

### 3.3 按前向顺序查算子

下面的内部默认值用于定位代码。开关是否生效还取决于模型分支、输入形状以及实际加载的 SDK。建议先从 `service/launch_config.json` 确认最终参数。

| 阶段 | 查看哪些参数和行为 |
|---|---|
| 文本输入、Embedding | Qwen4 读取 ModelSlim 逐层描述，优先使用权重中的 `chat_template.jinja`。`SGLANG_KUNPENG_QWEN_VISION=0`。Qwen3.8 默认 1，文本请求无需图像 |
| Norm 与投影 | `SGLANG_KUNPENG_QWEN_NORM_FULL_OCCUPANCY_ROWGROUPS`、`...PARTIAL_OCCUPANCY_ROWGROUPS` 控制归一化分组。`tools/gemm_tiling.plan` 传给矩阵内核 |
| 大、小矩阵 | `KUTACC_INT8_LARGE_M_MACRO_M96=1`、`KUTACC_BF16_SMALL_M_FULL_K`、`KUTACC_BF16_SMALL_OUTPUT_DOT` 对应不同形状的实现选择 |
| Qwen3.8 GQA | `SGLANG_KUNPENG_QWEN_PREFILL_BACKEND=kutacc`、`KUTACC_FLASH_QUERY_ROWS=256`，配合 packed KV 工作区与短 query 读出。服务每次最多接收 4096 行 Prefill，KV 页大小 64 |
| Qwen4 QSA | `SGLANG_KUNPENG_KV_SHARE_GROUP=4`、`SGLANG_KUNPENG_INDEXER_SHARE_GROUP=4`，索引 K 为 BF16。`SGLANG_KUNPENG_QWEN4_PREFILL_READ_SNAPSHOT=1` 允许复用 V 和索引 K 的临时快照 |
| QSA 内核 | [qwen4/qsa.py](../../../../python/sglang/srt/hardware_backend/cpu_kunpeng/qwen4/qsa.py) 要求捕获中、行数超过 128 且 SME 暂存不超过 32 MiB 才启用该快照。KuTACC 负责稀疏 QK 打分，SGLang 处理槽映射、归一化和 V 累加 |
| GDN | `SGLANG_KUNPENG_GDN_PREFILL_TILELANG=0`。Qwen3.8 验证默认走 TileLang，Qwen4 的 `SGLANG_KUNPENG_GDN_VERIFY_TILELANG=0` 使用原生验证，`SGLANG_KUNPENG_QWEN_GDN_TRANSPOSE=4` 选择 Prefill SME 转置路径。检查点放置由独立资源参数控制 |
| FFN / MoE | Qwen3.8 单机 `EP_SIZE=1`。Qwen4 `EP_SIZE=16`，与 TP16 共用 16 个进程，冗余专家数固定 0。`KUTACC_FUSEDMOE_TILEBUF=6144` 是内部行分块参数，不能用来改变服务的 Prefill 长度 |
| 通信 | 默认异步模式 `KUPL_EXECUTOR_COUNT=33`、`KUPL_EXECUTOR_BACKEND=pthread`、`KUPL_SHM_TYPE=sls`、`KUPL_SHM_ON_PACKAGE=y`、`KUPL_SHM_ENABLE_HUGEPAGE=y`。容量从单机或 PD 模式派生 |
| LM Head 与 Draft | Draft 复用配套权重和推测解码接口。Qwen4 按实际接受行数选图，检查各请求的真实提交长度 |

Qwen4 TP16 内部策略集中在 [qwen_tp16_kernel_defaults](tools/deployment_defaults.sh)。例如 `KUTACC_Q4_HC10_MODE` 对应 HC，`KUTACC_Q4_MOE_COMPACT` 对应 MoE，`SGLANG_KUNPENG_QWEN4_QSA_GROUPED_INDEX` 对应索引处理，`SGLANG_KUNPENG_QWEN4_MTP_OPT` 对应推测解码。部署脚本会将 GROUPED、SPLIT、PACKED 三个索引选项同步给 KuTACC。它们是配套实现选项，通常无需逐项填写。判断一条请求实际走的内核还需结合图和输入形状。

### 3.4 调整 Qwen4 Draft Extend 五档图

在 `config/model/config.qwen4_35a3b.single.sh` 中设置。首次进入 Draft Extend 时捕获所列档位，后续取能容纳本批实际行数的最小档。填充行不提交状态。

```bash
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS="4,8,16,24,32"
```

档位须严格递增，末档至少覆盖 `4 × MAX_RUNNING_REQUESTS`，且不能超过 32。八并发时末档需要 32。空串关闭这组固定档位。档位按验证行数计算，与并发数不同。具体约束见 [parse_buckets](../../../../python/sglang/srt/hardware_backend/cpu_kunpeng/qwen4/draft_bucket.py)。保持 `SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD=0`。Qwen3.8 和 Qwen4 的 Prefill 均使用公共二次幂填充，和 Draft Extend 的五档配置相互独立。

<a id="versions"></a>
## 4. 增量发布的判断和核验

日常命令和输出位置见 [README 部署目录](README.md#layout)与[修改后操作表](README.md#changes)。以下解释如何判断一次更新实际执行了哪些工作。Qwen4 使用 `$DEPLOYMENTS_BASE/qwen4_35a3b/single`，Qwen3.8 使用 `$DEPLOYMENTS_BASE/qwen38_27b/single` 或 `pd`。同一模型两种模式共用构建缓存，各自维护发布版本和实例。

### 4.1 update 怎么决定是否编译、是否打包

[run.sh](run.sh) 的 `update` 和 `deploy` 都进入 [package.py](tools/package.py) 的增量流程。前者完成发布即返回，后者继续启动这次选中的确切版本。下面按默认未指定 `--from` 和 `RELEASE_ID` 的情况说明。

1. **查可复用的原生库。** 读取当前版本的 `release/KERNEL_BUILD.json`。核对 `sgl-kernel/csrc`、`sgl-kernel/include` 的文件摘要和 KuTACC、KuPL 动态库。符合条件时再核对构建签名，包括源码路径、解释器、Torch ABI、编译器、SDK 路径及头文件、编译选项。匹配时复用当前发布包的原生库，日志会提示“复用父部署原生库，跳过CMake”。即使跳过编译，也可能运行 Python 和工具链检查。
2. **需要构建时使用 [build_kernel.py](tools/build_kernel.py)。** 若构建缓存中已有同一组原生输入的完整产物，可以直接复用。否则在缓存内运行 CMake，按依赖决定哪些编译单元要重建。构建签名冲突时应切换缓存并重新构建。不要删除其他服务的构建目录。
3. **决定是否新增版本。** [releases.py](tools/releases.py) 的 `code_digest` 覆盖 run.sh、start.py、VERSION.json、tools/、python/sglang/、sgl-kernel/python/sgl_kernel/ 和原生构建标识。工作树中的增删改都能触发变化，无需先提交 Git。用户配置和 Markdown 不参与此判断。摘要与当前版本相同时，校验原包和镜像后直接返回。只改文档时，旧发布包内冻结的文档不会自动更新。
4. **有变化时写入新目录。** 将最新 Python、工具及原生库放入新的 `releases/<版本号>/release/`。与上版相同且支持复用的文件采用硬链接。每个版本保留配置快照，启动仍读取命令指定的外部配置。
5. **逐 rank 准备镜像并发布。** [prepare_numa_images.py](tools/prepare_numa_images.py) 为每个新 rank 目录复用上版同一 rank 的运行文件，按新包刷新 sgl_kernel 的 Python 引用，按需复制变化的原生库。16 个目录并不代表 16 次全量复制。镜像和内容核验通过后才更新 `current.json`，不会切换已运行实例。

### 4.2 从哪里确认复用了什么

在源码 deploy 目录设置 CFG 后，以下命令只读取**当前默认版本**的发布记录。若设置了 RELEASE_ID 或服务已运行，请另外核对实例的 STATE.json。

```bash
(
  set -e
  export DEPLOY_TOOLS="$PWD"
  source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
  qwen_load_config "$CFG"
  "$CLIENT_PYTHON" -B -S - "$DEPLOY_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
version = json.loads((root / "current.json").read_text())["release_id"]
release = root / "releases" / version
print("默认版本", version)
for name, keys in [
    ("PACKAGE.json", ("phase", "incremental_parent", "payload_files")),
    ("numa_images/images.json", ("full_runtime_copies", "changed_kernel_native")),
]:
    info = json.loads((release / name).read_text())
    for key in keys:
        if key in info:
            print(key, info[key])
PY
)
```

| 证据 | 如何解读 |
|---|---|
| 更新前后的 `current.json` 及控制台输出 | 版本号未变且提示“发布内容未变化”时，本次沿用了原包。原包内的计数属于创建它的那一次发布 |
| `PACKAGE.json` | `incremental_parent` 是复用来源。`payload_files.linked` 和 `copied` 统计参与比对的应用文件，不含各 rank 镜像。不要用 `native_recompiled` 单独判断编译情况，打包和编译分开执行 |
| `numa_images/images.json` | 增量更新时 `full_runtime_copies=0` 表示没有全量复制运行时。`changed_kernel_native=[]` 表示没有需要重新复制的内核库。首次完整打包可能没有这两个字段 |
| `numa_images/rank0/common_ops_receipt.json` | 增量更新时 `common_reused` 说明该 rank 是否复用了上版的 common_ops，其他 rank 查看各自文件 |
| `KERNEL_BUILD.json`、`logs/build/<时间>/build.log` | 本地构建记录中 `native_build_invoked` 表明该次是否调用原生构建，`changed_native_inputs` 列出输入变化。实际重编范围看对应日志。若直接跳过构建，本地记录可能仍是上一次的 |

### 4.3 完整重建、失败与回退

- 普通 `pack` 需要完成的构建记录，默认完整准备镜像。`bash run.sh build "$CFG" --full` 只用于相同工具链缓存内清理重编，不会更新发布指针。
- 换 Python ABI、SDK、编译器、编译选项或搬动源码时，安装新依赖，在模型配置指定新的 `BUILD_CACHE_DIR`，按 [README 分步构建](README.md#changes)执行。原生依赖集合改变且提示需要完整 pack 时，不传 `--from`。增量硬链接要求父子版本在同一文件系统。
- 发布失败时保留失败目录和日志，原有 `current.json` 不变。若已发布成功但启动失败，默认指针可能已切换。先核对服务状态与清理，再把 `RELEASE_ID` 设为旧版本目录名，配合兼容的外部配置执行 `start`。固定版本时不能发布，恢复自动选择前清空该字段。
- 不要原地修改或搬动已发布目录。镜像中存在绝对路径链接，运行依赖和权重仍需在目标机器上准备。换机时从源码和配套环境重新发布。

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

单机停止后在实例目录查看 `resources_after.json`，确认 `service_cleanup_confirmed`、`pages_restored` 为 true 且 errors 为空。调频与恢复记录分别见 `frequency_summary.json` 和 `frequency_restore.json`。频率条件未满足时先排查硬件环境再比较性能。

断开终端时，管理进程可能仍在运行。`stop` 发送停止请求，等待单机 `cleanup=confirmed` 或 PD 集群确认退出。若进程已异常消失，先核对本作业的进程、共享资源和大页恢复记录。保留现场，不直接删除锁、共享窗口或其他实例文件。

`bash run.sh prune "$CFG"` 只预览可清理的已结束日志。只有添加 `--apply` 才删除符合策略的日志。默认使用 `LOG_KEEP_DAYS=7` 和 `LOG_KEEP_RUNS=5` 筛选。单条日志轮转默认 `LOG_MAX_MIB=16`、`LOG_BACKUPS=2`，服务日志级别 `LOG_LEVEL=info`。当前、活动或清理未确认的实例受额外保护。版本、构建缓存和实例状态需单独管理，工具不会自动删除历史发布。
