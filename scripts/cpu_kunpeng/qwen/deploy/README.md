# Qwen 920F 部署

统一入口为 `bash run.sh ACTION /绝对路径/config.sh`。配置和运行输出放在源码外的 `DEPLOY_DIR`。本示例是4个Prefill节点（TP16×PP4）和1个Decode节点（TP16），MTP3，支持文本及多模态。

## 1. 环境与配置

选择 `config.single.sh`（单节点混合）或 `config.pd.sh`（4P+1D），共用 `config.paths.sh` 中的路径。
配置可复制到独立目录，但这三个文件须放在一起；不要编辑只读release里的副本。
简明使用说明、两个资源开关及五节点分工见 [DEPLOYMENT_CONFIG.md](DEPLOYMENT_CONFIG.md)。
`config.example.sh` 保留为PD示例入口。换机器至少核对以下内容。

| 配置 | 含义 |
|---|---|
| `SGLANG_SOURCE` / `DEPLOY_DIR` | 本次源码和新的部署输出目录，不覆盖旧release |
| `MODEL_PATH` / `SPECULATIVE_DRAFT_MODEL_PATH` | 主模型及Draft权重 |
| `PYTHON` / `CLIENT_PYTHON` | 推理Python 3.12环境 / 仅运行标准库控制脚本的Python |
| `CC` / `CXX` / `COMPILER_RUNTIME_LIB` | 配套毕昇编译器及运行库；libomp.so来自编译器环境 |
| `KUTACC_PREFIX` / `KUPL_PREFIX` | 对应SDK的include/lib前缀 |
| `TL_ROOT` / `TVM_LIBRARY_PATH` / `TVM_IMPORT_PYTHON_PATH` | Kunpeng TileLang及其TVM路径，启用TileLang时需要 |
| `PERF_TUNE` | 公共非root代理、驱动、大页和调频脚本目录 |
| `PD_NODE_HOSTS` / `PD_ADVERTISE_HOSTS` | 已申请节点及可达IP，先P后D；工具不申请节点 |
| `PD_SSH_OPTIONS` / `PD_IB_DEVICE` / `PD_NET_INTERFACE` | SSH连接选项、RDMA设备和控制网卡 |

PD 模式使用当前用户和已信任的计算节点主机密钥。启动前请确认各节点可用密钥非交互登录。

该核表要求aarch64、608 CPU、TP16；DDR NUMA0–15每NUMA 38 CPU，HBW NUMA16–31。同为920F但NUMA/CPU编号不同，需要调整核表。还需准备RDMA设备、驱动、cmake、ldd、taskset、numactl及已授权的公共非root机制。

通用服务参数使用公共名称，由启动工具转为原生SGLang命令行参数，没有新增模型前向接口：

| 配置 | SGLang接口 |
|---|---|
| `MODEL_PATH` | `--model-path` |
| `CONTEXT_LENGTH` | `--context-length` |
| `SERVER_PORT` / `DIST_PORT` | `--port` / `--nccl-port`及默认分布式初始化地址 |
| `MAX_RUNNING_REQUESTS` / `MAX_TOTAL_TOKENS` | `--max-running-requests` / `--max-total-tokens` |
| `TP_SIZE` / `PP_SIZE` / `NNODES` / `NODE_RANK` | 对应TP、PP和多节点参数 |
| `ATTENTION_BACKEND` / `TOOL_CALL_PARSER` / `RANDOM_SEED` | 对应backend、parser、seed参数 |

PD模式只填写 `PD_PREFILL_*` 和 `PD_DECODE_*` 的请求/KV容量；工具为各角色生成上表中的单节点参数。Router端口单独由 `PD_ROUTER_PORT` 配置。示例 `CONTEXT_LENGTH=263168` 包含256k输入输出总容量及1024个额外槽位，不表示256k输入再额外输出256k。

### TileLang配套环境

本次配套版本：

- KuTACC 需提供 `kutacc_prefill_kv_major_workspace_bytes` 和 `kutacc_prefill_kv_major_bf16`。若使用不支持 KV-major 的旧 SDK，请在所选配置中设置 `export SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR=0` 和 `export KUTACC_FLASH_QUERY_ROWS=128` 并重新构建验证。
- [KuPL](https://atomgit.com/kunpengcompute/kupl)：`sglang_830`分支，`07c66678448819faae8c06a8eaf66d32145d8926`，库版本1.26.2.0，含SLS映射重试/错误清理修复。
- [Kunpeng TileLang](https://gitcode.com/gfdskl/tilelang-kunpeng)：`sve_instruction`分支，`8535e4c0d1f0e38e05488a6a78937bda75455ec3`（`gdn_prefill` 需要该版本提供的 `T.sve.dot`/`T.sve.fma`，不能使用旧 `sve_instruction_1116`）。
- 毕昇：HPCKit 26.0.RC1。Python环境还需SGLang依赖，以及TileLang要求的Cython、ml_dtypes、tornado等依赖。

TileLang是外部SDK；`run.sh build`编译SGLang C++扩展，不下载或重建TileLang。换环境时，先按该SDK安装说明准备匹配环境。对应原生构建方式为：

```bash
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

在已分配计算资源上编译SDK，不在登录节点编译。最后一行将SDK登记到选定Python环境，供NUMA副本正常导入；仅填写TL_ROOT不能代替这一步。启用 `SGLANG_KUNPENG_GDN_VERIFY_TILELANG=1` 后，pack/check会核对TileLang/TVM依赖、`T.sve`（含 `gdn_prefill` 需要的 `dot`/`fma`）及原生库内容。`SGLANG_KUNPENG_TL_OP_PRECOMPILE=1`复用上游预编译流程，实际核验TileLang的`target="pto"`编译入口；它不是TVM的同名target kind。batch=1沿用上游配置的C++回退。关闭TileLang时不要求这些SDK文件。

`TILELANG_CACHE_DIR`必须为当前节点可写目录，示例使用本地 `/tmp/${USER}_qwen_tilelang`。同节点TP ranks共享缓存，不同节点各自缓存；可按部署版本设置目录。此集群共享ODC目录出现过缓存文件锁长等待，故不作为默认缓存位置。源码/SDK仍可放共享目录。

## 2. build → pack → start

日常改动使用[增量构建与更新说明](INCREMENTAL.md)：固定源码和`BUILD_CACHE_DIR`，Python更新跳过CMake，C++只编受影响对象，新增部署用`run.sh update CONFIG --from OLD_DEPLOY_DIR`复用运行库及NUMA副本。配置参数调整直接重启原部署即可。


```bash
TOOL=/你的源码/scripts/cpu_kunpeng/qwen/deploy
CONFIG=/你的配置/config.pd.sh  # 单节点改为config.single.sh
mkdir -p "$(dirname "$CONFIG")"
cp "$TOOL"/config.{paths,pd,single}.sh "$(dirname "$CONFIG")/"
# 修改config.paths.sh中的环境路径，以及对应模式的节点、端口和容量。
bash "$TOOL/run.sh" build "$CONFIG"
bash "$TOOL/run.sh" pack  "$CONFIG"
bash "$TOOL/run.sh" plan  "$CONFIG"
bash "$TOOL/run.sh" check "$CONFIG"
bash "$TOOL/run.sh" start "$CONFIG"
```

- `build`：使用`BUILD_CACHE_DIR`持久CMake缓存增量编译；未配置时使用`DEPLOY_DIR/build`，记录`KERNEL_BUILD.json`。加`--full`显式clean-first。
- `pack`：冻结应用、算子、工具和依赖记录到 `release`，生成16份rank私有NUMA镜像到 `numa_images`。输出为目录；不打包整套SDK或模型权重。
- `plan`：仅展示拓扑和角色覆盖，不联网、不分配资源。
- `check`：检查发布、SSH、依赖和网络，不等同整模验收。
- `start`：使用已冻结发布启动；进入READY前进行真实预热。不自动重新编译或申请节点。

另开终端执行 `bash "$TOOL/run.sh" status "$CONFIG"` 或 `bash "$TOOL/run.sh" stop "$CONFIG"`。Ctrl-C同样触发本次服务收尾；资源恢复确认后再释放调度作业。

修改Python/部署脚本后，使用新DEPLOY_DIR执行`run.sh update CONFIG --from OLD_DEPLOY_DIR`；无需C++构建或整套NUMA重拷贝。C++/头文件变化交给持久CMake缓存增量构建，并只复制变化的原生库。旧release不原地覆盖；SDK/Python ABI/编译器变化需新缓存和完整pack。

同一共享环境的多个节点可复用一份pack，各节点的进程、实例状态和日志独立。不同Python/SDK/系统ABI、绝对路径或NUMA布局，需要重新build/pack，不能只修改config后搬用旧NUMA镜像。

单节点可设置 `DEPLOY_MODE=single`，另填 `SHM_MIB`、`MAX_RUNNING_REQUESTS`、`MAX_TOTAL_TOKENS`；`SERVER_HOST`默认0.0.0.0，拓扑默认TP16/PP1。PD节点配置由工具生成，不必手工填写这些值。

## 3. SHM、HBW和权限

对外SHM仅保留两个角色配置：

```bash
export PD_PREFILL_SHARED_HBW_SHM_MIB=384
export PD_DECODE_SHARED_HBW_SHM_MIB=128
```

工具生成每个节点的 `SHM_MIB`，统一推导KuPL窗口大小和私有池预算。底层 `SGLANG_KUNPENG_*SHM*` 字段由工具生成，不再在总配置中重复填写。数值单位均为MiB、每rank计。

| 每rank | Prefill | Decode |
|---|---:|---:|
| 主HBW预算 | 4000MiB | 4000MiB |
| KuPL共享窗口 | 384MiB | 128MiB |
| 私有HBW池 | 3616MiB | 3872MiB |
| 最大请求 / KV token容量 | 32 / 524544 | 8 / 358400 |
| Target换入 / 双镜像 | 关闭 / 关闭 | 开启 / 开启 |
| Prefill工作区HBW | 开启 | 关闭 |
| Draft驻留 | 关闭 | 开启 |

KuPL使用 `KUPL_SHM_TYPE=sls`、`KUPL_SHM_ON_PACKAGE=y`、`KUPL_SHM_ENABLE_HUGEPAGE=y` 原生HBW大页窗口。内部保留的“split”字段只表示共享/私有容量拆分，不再由Qwen自行创建共享映射。除4000MiB主预算外，两个显式同步窗口及三个KuPL内部fence窗口另需10MiB。自动预留为每HBW NUMA **2005个2MiB大页，即4010MiB**；两种角色相同。

非root配置统一为 `SGLANG_ENABLE_NOROOT_USER=1` 和 `SGLANG_KUNPENG_NOROOT_PROXY_PATH="$PERF_TUNE"`，按公共顺序执行SDMA驱动、ZCopy驱动、大页权限和SDMA阈值脚本，再准备本次大页与频率。节点必须已分配给当前服务，不能与其他模型共享执行驱动重载。

`HBM_HUGEPAGE_MODE=ensure`按需补大页；`check`仅核验。`CPU_FREQ_MODE=apply`设置目标频率，`keep`保持当前值。当前计算核目标2000MHz，恢复值1550MHz是本集群配置，换机器需确认。停止时恢复本次记录的资源设置。

## 4. 配置迁移与历史开关

通用参数去除旧QWEN前缀，例如 `QWEN_CONTEXT_LENGTH→CONTEXT_LENGTH`、`QWEN_HTTP_PORT→SERVER_PORT`、`QWEN_MAX_RUNNING_REQUESTS→MAX_RUNNING_REQUESTS`、`QWEN_TP_SIZE→TP_SIZE`、`MODEL→MODEL_PATH`。PD请求容量继续使用 `PD_PREFILL_*` / `PD_DECODE_*`，不再同时填写通用基值。新版本请从新模板生成配置，不混用旧config；旧release仍使用自己的旧配置。

保留当前有效取值，仅将六个历史开关改为功能命名；以下名称均带 `SGLANG_KUNPENG_` 前缀：

| 旧后缀 | 新后缀 |
|---|---|
| `P2_NORM_REDUCE_KEEP_SILU` | `QWEN_GDN_NORM_REDUCE_KEEP_SILU` |
| `P2_REFERENCE_VECTOR_WIDTH` | `QWEN_GDN_NORM_VECTOR_WIDTH` |
| `P2_AR_SMALLROW_COPY` | `QWEN_AR_SMALLROW_COPY` |
| `P2_GDN_HEAD_PARALLEL` | `QWEN_GDN_HEAD_PARALLEL` |
| `P20_GDN_POSTCONV_STRIDED` | `QWEN_GDN_POSTCONV_STRIDED` |
| `P2_DECODE_CONV_REQUESTS` | `QWEN_GDN_CONV_REQUEST_PARALLEL` |

删除无消费者的旧配置项：typed-gate、MTP-MLP-tail、Prefill resident/stream及GQA stream/prefetch/layer-pipeline。没有删除仍被调用的算子、图注册符号或修改计算精度。模型专用选项继续保留Qwen标签；上游TileLang开关保持原名。

## 5. 日志与目录

`DEPLOY_DIR`中，`build`为编译结果，`release`为冻结发布，`numa_images`为可复用副本；`instances/<实例ID>`保存配置、PID和资源恢复记录；`cluster/runs/<集群ID>`保存拓扑及各角色配置。

持续日志放 `logs/instances`、`logs/driver` 及对应集群运行目录。默认每流16MiB、2份备份（最多48MiB），不记录请求正文，不启用profile/replay；SDK自行写出的文件和一次性build/pack日志另计。`LOG_KEEP_DAYS=7` / `LOG_KEEP_RUNS=5`为历史策略，不自动删除发布：

```bash
bash "$RUN" prune "$CONFIG"          # 预览
bash "$RUN" prune "$CONFIG" --apply  # 清理已结束且收尾确认的旧日志
```

当前活动、资源未确认恢复的实例不会清理；release、镜像、STATE/PLAN/配置和构建记录均保留。
# Prefill长度分桶与启动预热

精简配置默认将Prefill补齐到64、128、256、512、1024、2048、4096行。
请求的真实长度、KV槽及GDN/卷积序列边界不变；padding行的KV槽为-1。
混部实例及PD集群在READY前分别经过两轮逐桶请求：第一轮捕获Target和启用的Draft图，第二轮回放。
预热结束通过原flush_cache接口释放请求缓存，保留图；记录为`PREFILL_GRAPH_WARMUP.json`。
PD预热经真实Router和传输路径执行，各节点原有资源归属及清理流程不变。

默认预热覆盖单请求，其他batch组合仍按自身签名单独捕获；默认40条图缓存不会被七个长度桶耗尽，
但大量不同batch组合仍可能淘汰条目。设置`PREFILL_GRAPH_WARMUP_TOKENS=""`可跳过预热；
如需回退精确长度行为，同时设置`SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=0`。
若服务只处理按 4096 整块切分的长输入，可在单节点或 PD 配置中写入
`export PREFILL_GRAPH_WARMUP_TOKENS=4096`。也可写入升序子集，如 `1024,4096`。
这只缩短 READY 前的预热流程。未覆盖的尾块、不同批次或其他签名可能在首个请求上捕获。
回执中的 `unprimed_buckets` 会列出未主动预热的长度。默认仍预热全部长度。
已有冻结部署包不会因开发源码更新而变化，需执行Python/工具增量更新后重启。

## Qwen3.8 Prefill 的可选配置

在构建部署包前按需设置。以下是单节点混部和 4P+1D 的实验参数，保留默认配置即可继续使用原调度。

| 配置文件 | 实验设置 | 生效范围 |
|---|---|---|
| config.paths.sh | `export SGLANG_KUNPENG_QWEN_NATIVE_POINTWISE=1` | 为支持的布局启用原生复制、拼接、状态和逐元素运算。其余布局沿用兼容实现。 |
| config.single.sh | `export SGLANG_KUNPENG_QWEN_INTERLEAVE_FIRST_DECODE=1` | 混部 PP1 在请求完成 Prefill 后为首轮 Decode 留一次调度机会。能缩短首两包间隔，需同时观察整批吞吐。 |
| config.pd.sh | `export PD_PREFILL_LAYER_PARTITION=18,17,16,13` | 仅用于 64 层、四段 Prefill，每段 4 层 GQA。默认保留 19,16,16,13。 |

长历史 GQA 的 16 行 KV 打包位于外部 KuTACC 库。以上环境变量不会更新该库。变更后需打包到新目录并重新启动服务。
