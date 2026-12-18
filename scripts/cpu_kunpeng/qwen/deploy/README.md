# 在 920F 上启动 Qwen

第一次接手请从这里开始。以下命令在已分配的完整 920F 节点上执行，用 Bash，脚本不会申请节点。单机服务占用整台机器。启动会调用站点的 `root_proxy`，可能调整大页、驱动和频率。先确认节点归属及站点策略。

## 1. 选一个模型

从解压后同时包含 `sglang/` 和 `kutacc/` 的目录开始。下文以 Qwen4 为例，后续操作都在 `deploy/` 下执行。

```bash
cd sglang/scripts/cpu_kunpeng/qwen/deploy
CFG=config/model/config.qwen4_35a3b.single.sh
```

| 模型和服务 | 将 `CFG` 设为 | 默认能力 |
|---|---|---|
| Qwen4 35B-A3B | [config/model/config.qwen4_35a3b.single.sh](config/model/config.qwen4_35a3b.single.sh) | 单机文本，TP16、EP16、MTP3，16k/1k，最多 8 路 |
| Qwen3.8 27B | [config/model/config.qwen38_27b.single.sh](config/model/config.qwen38_27b.single.sh) | 单机，TP16、MTP3，保留视觉入口 |
| Qwen3.8 27B PD | [config/model/config.qwen38_27b.pd.sh](config/model/config.qwen38_27b.pd.sh) | 四个 Prefill 节点加一个 Decode 节点，先看 [PD 步骤](ADVANCED.md#pd) |

Qwen 部署统一使用 `bash run.sh <操作> "$CFG"`。脚本先应用[内部默认值](tools/deployment_defaults.sh)，再按**路径 → 单机或 PD 公共配置 → 模型配置**的顺序读取三份用户文件。同名参数以后一次显式赋值为准。要覆盖默认值，直接在对应文件中写 `export 参数名=值`。可以把整个 `config/` 复制到自己的目录，保留目录层次，将 `CFG` 改成副本中模型文件的绝对路径。

## 2. 换成机器上的路径

打开 [config/config.paths.sh](config/config.paths.sh)。文件里有集群参考值，先核对下面五组。只需要准备选中模型的权重。

| 变量 | 应填内容 |
|---|---|
| `QWEN4_35A3B_MODEL_PATH` 或 `QWEN38_27B_MODEL_PATH` | 权重根目录，含配置、分词器和配套 MTP。Qwen4 还要有 `quant_model_description.json` |
| `DEPLOYMENTS_BASE` | 可写的部署根目录。默认 `$HOME/qwen_deployments`，同一模型重复使用 |
| `PYTHON`、`CLIENT_PYTHON` | 预装 Torch 和 SGLang 运行依赖的 Python 3.12、控制脚本用的 Python 3.9+ 可执行文件 |
| `BISHENG_ROOT`、`KUPL_PREFIX`、`KUTACC_PREFIX` | 毕昇根目录、KuPL 安装前缀、配套 KuTACC 安装前缀。后两者包含 `include/` 和 `lib/` |
| `PERF_TUNE`、`TL_ROOT`、`EXTRA_LIBRARY_PATH` | 授权代理及配套脚本目录、Qwen3.8 验证所需的 TileLang、额外动态库目录 |

单机端口、通信窗口、测试长度和频率、大页的覆盖示例在 [config/config.single.common.sh](config/config.single.common.sh)。默认监听 `0.0.0.0:31086`，仅本机访问时可改为 `127.0.0.1`。本版前缀缓存保持关闭。Qwen3.8 默认需要含 `T.sve.dot` 和 `T.sve.fma` 的 TileLang，请先核对[配套版本](ADVANCED.md#tilelang)。Qwen4 默认不加载 TileLang。

## 3. 准备 KuTACC 并启动

若已有本次配套的 KuTACC，直接执行下面的 `check`。只有源码时，先进入同级 `kutacc/`，用 KuTACC 自带的构建脚本安装一次。选一个独立的 `KUTACC_PREFIX`，不要覆盖其他服务的库。需要节点上已有毕昇、KuPL、CMake 和对应系统依赖。

```bash
(
  set -e
  export DEPLOY_TOOLS="$PWD"
  source "$DEPLOY_TOOLS/tools/deployment_defaults.sh"
  qwen_load_config "$CFG"
  source "$BISHENG_ROOT/env/setvars.sh"
  export CPATH="$KUPL_PREFIX/include:${CPATH:-}"
  export LIBRARY_PATH="$KUPL_PREFIX/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$KUPL_PREFIX/lib:$EXTRA_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
  cd "$SGLANG_SOURCE/../kutacc"
  bash ./build.sh --cleanup=off --parallel_backend=kupl --install_path="$KUTACC_PREFIX"
)
```

第一次 `check` 检查路径和配置。`deploy` 自动构建 sgl_kernel、打包、准备 16 份 NUMA 副本并在前台启动。看到 `READY` 再发请求。

```bash
bash run.sh check "$CFG" && bash run.sh deploy "$CFG"
```

分步部署时，用 `run.sh build` 编译 sgl_kernel，用 `run.sh pack` 打包，再检查并启动。已发布之后的单机 `check` 还会核对运行库、镜像、核表和大页容量。

```bash
bash run.sh build "$CFG" &&
bash run.sh pack "$CFG" &&
bash run.sh check "$CFG" &&
bash run.sh start "$CFG"
```

## 4. 发请求、测试和停止

单机服务保持前台运行。在同节点另开终端，进入相同的 `deploy/` 目录，重新设置相同的 `CFG`。PD 服务通过 Router 发请求。

```bash
CFG=config/model/config.qwen4_35a3b.single.sh
bash run.sh status "$CFG"
bash run.sh request "$CFG"
bash run.sh bench "$CFG"
```

单机 `bench` 由 [tools/bench.py](tools/bench.py) 统一执行，读取 [config.single.common.sh](config/config.single.common.sh) 的 `BENCH_*` 参数。默认用重复短文本，先做 16k/16 预热，再做一轮 16k/1k 单并发。输出路径里有 `SUMMARY.json`。这是合成输入，不能代替 coding 测试。结束时执行下列命令，等待状态显示 `STOPPED` 并核对清理结果。

```bash
bash run.sh stop "$CFG"
bash run.sh status "$CFG"
```

## 5. 第二次怎么跑

| 发生了什么 | 下一步 |
|---|---|
| 正常停服，或仅改端口、容量、调度、预热 | 在原源码入口用 `bash run.sh start "$CFG"`，沿用已发布版本 |
| 只改 `BENCH_*` | 对已就绪的单机服务重新运行 `bench` |
| 改 Python、部署工具或 sgl-kernel 源码 | `bash run.sh update "$CFG"` 只发布。核对后再 `start`，也可以停服后直接 `deploy` |
| 换 SDK、编译器或 Python ABI | 选新 `BUILD_CACHE_DIR`，重新 `build` 和 `pack`。详见 [更新规则](ADVANCED.md#versions) |
| 请求中断或终端断开 | 先 `status`，检查旧进程和资源是否已释放，再选择重启或停止。无需换输出目录 |

## 6. 启动失败先查哪里

| 现象 | 先查 |
|---|---|
| 找不到权重、`libomp.so`、`libkupl.so`、`libkutacc.so` 或 sparse QK | [路径与动态库](ADVANCED.md#paths)，核对头文件和实际加载的库 |
| 大页不足、`/dev/zdax` 权限错误、频率不达标 | [资源与核表](ADVANCED.md#resources)，确认整机空闲，检查代理及本次实例日志 |
| 端口占用、旧实例、预热卡住 | [实例与日志](ADVANCED.md#logs)，查看 `STATE.json`、`launcher.log` 和 `rank0.log` |
| 想调整上下文、交换、MTP 或五档预热 | [资源参数](ADVANCED.md#resources) 和 [框架与算子开关](ADVANCED.md#options) |
