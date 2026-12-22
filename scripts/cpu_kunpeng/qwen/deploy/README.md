# 在 920F 上启动 Qwen

**首次部署或改了代码，用 `deploy`。已有发布包，只改了运行参数或正常重启，用 `start`。**

<a id="setup"></a>
## 1. 选择模型

在已分配的完整节点上使用 Bash 4.2+。以 Qwen4 单机为例，后续命令都在这个目录执行。

```bash
cd sglang/scripts/cpu_kunpeng/qwen/deploy
CFG="$PWD/config/model/config.qwen4_35a3b.single.sh"
```

Qwen3.8 单机请将 CFG 换成 [config/model/config.qwen38_27b.single.sh](config/model/config.qwen38_27b.single.sh)，并准备 [TileLang](ADVANCED.md#tilelang)。多机服务见 [Qwen3.8 PD 部署](ADVANCED.md#pd)。

## 2. 配置路径和常用开关

首次部署先改 [config/config.paths.sh](config/config.paths.sh)，填好模型权重、Python、毕昇、KuPL、KuTACC、站点工具和部署目录。缺少配套 KuTACC 时先[编译安装](ADVANCED.md#kutacc-build)。确认站点允许启动脚本准备大页和调频后，其余参数可沿用模型默认值。

部署工具默认按 Python 3.12 拼接 `site-packages/torch` 路径并校验解释器版本；在 Python 3.11 环境设置 `SGLANG_KUNPENG_PYTHON_VERSION=311` 切换到 3.11。

| 配置文件 | 常用参数 | Qwen4 默认值 |
|---|---|---|
| [单机公共配置](config/config.single.common.sh) | `SERVER_HOST`、`SERVER_PORT` | `0.0.0.0:31086`，仅本机访问可改为 `127.0.0.1` |
| 单机公共配置 | `BENCH_INPUT_TOKENS`、`BENCH_OUTPUT_TOKENS`、`BENCH_CONCURRENCY` | 16384、1024、1，只影响内置压测 |
| [Qwen4 模型配置](config/model/config.qwen4_35a3b.single.sh) | `CONTEXT_LENGTH`、`MAX_TOTAL_TOKENS`、`MAX_RUNNING_REQUESTS` | 单请求 1M（1023K 输入 + 1K 输出），最多 8 路共享 1056768 个 KV 槽 |
| Qwen4 模型配置 | `QWEN_PREFIX_CACHE` | 1 开启前缀缓存，0 关闭 |
| Qwen4 模型配置 | `SGLANG_ENABLE_MTP`、`SGLANG_SPECULATIVE_NUM_STEPS` | 本版固定开启 MTP，草稿步数为 3 |

1M 是输入和输出的总预算，包含聊天模板和思考内容。8 路共享容量，不能每路同时跑满 1M。缩小容量见[配置示例](ADVANCED.md#capacity)。

在聊天请求中用 `chat_template_kwargs.enable_thinking` 控制思考，见 [请求示例](ADVANCED.md#thinking)。其他参数见 [开关手册](ADVANCED.md#qwen4-optimized)。

<a id="start"></a>
## 3. 启动服务

**下面两条命令选一条。** 服务在前台运行，看到 `READY` 后再发请求。

**首次部署或改了代码**，按需编译、打包并启动。

```bash
bash run.sh deploy "$CFG"
```

**已有发布包**，只改了运行配置或正常重启时直接启动。

```bash
bash run.sh start "$CFG"
```

<a id="layout"></a>
发布内容写入 `DEPLOYMENTS_BASE`。Qwen4 默认在 `$HOME/qwen_deployments/qwen4_35a3b/single/` 下，`releases/` 存版本，`instances/` 存每次启动的配置和状态，`logs/` 存日志。无需手动复制文件。

<a id="test"></a>
## 4. 验证、压测和停服

在同一节点另开终端，重复第 1 步，使用相同的 CFG。按需执行以下命令。

| 命令 | 用途 |
|---|---|
| `bash run.sh status "$CFG"` | 查看服务状态和版本 |
| `bash run.sh request "$CFG"` | 发送一条简短请求 |
| `bash run.sh bench "$CFG"` | 运行压测。只改 `BENCH_*` 后可直接重测 |
| `bash run.sh stop "$CFG"` | 请求停服。用 `status` 确认已到 `STOPPED` |

<a id="changes"></a>
<a id="recover"></a>
## 5. 改动后怎么处理

**先用旧配置停服，再改配置或代码。** `start` 只加载已发布的代码。哪怕只改一行 Python 也要用 `deploy`，原生库和构建环境未变时会跳过 C++ 编译。

启动失败先执行 `bash run.sh check "$CFG"`，再查[实例日志](ADVANCED.md#logs)。需要分开定位编译或打包问题时，可逐步执行下面的命令。

```bash
bash run.sh build "$CFG" &&    # 编译 sgl_kernel
bash run.sh pack "$CFG" &&     # 生成发布包和 16 份 NUMA 镜像
bash run.sh start "$CFG"
```

只想增量发布、暂不启动时用 `bash run.sh update "$CFG"`。更换 SDK、完整重建或回退版本见[进阶手册](ADVANCED.md#versions)。
