# triton-cpu 接入 sglang 部署操作指南

本文面向需要在鲲鹏 CPU 环境上启用 triton-cpu / FlagGems 后端的开发者。按第 1–4 节顺序执行即可完成部署与启用；**启用 FlagGems/Triton-CPU 所需的 sglang 侧部署配置直接看 3.3；新部署尚无 manifest+artifacts 时先看 3.5**。

取值来源说明：命令与参数原样取自环境的实际执行记录（pip/conda/llvm/triton 命令清单）、 sglang 仓库合入 triton-cpu 支持后的代码（新增环境变量契约）。
本文统一使用工作区目录 `${WORKDIR}` 与 conda 环境名 `sglang_triton`（原执行记录中的实际路径与环境名已按此改写）；环境脚本默认以脚本所在目录作为 `WORKDIR`，也可在外部预先导出 `WORKDIR`。`<SGLANG_ROOT>` 表示 sglang 仓库根目录。
两处来源取值不一致时，以 triton-cpu 实际构建脚本/环境脚本为准并就地注明。

## 1. 前置依赖：conda 环境与 pip 依赖

本章是部署的前置依赖。建议使用conda安装python环境处理依赖。以下以conda环境名 `sglang_triton`、Python 3.12 为例；若已有可用环境，可直接激活后跳到 1.2。
部署工具与 `prepare_gems_replay.py` 默认按 3.12 解析；使用 Python 3.11 环境时需设置 `SGLANG_KUNPENG_PYTHON_VERSION=311`（见 3.2 节）。

### 1.1 创建并激活 conda 环境

```bash
# 用户自行安装并初始化 conda 后执行
conda create -n sglang_triton python=3.12
conda activate sglang_triton
```

> 若 `conda` 尚未进入当前 shell，请先按所用 conda 发行版的说明完成初始化（`conda init`）或执行 `source <conda-root>/etc/profile.d/conda.sh`。pip/conda 镜像源请按用户自身环境配置。

### 1.2 安装 triton-cpu / llvm 依赖 pip 包

在已激活的 `sglang_triton` 环境内，按以下顺序逐条执行（包名、版本与索引参数照抄自实际安装记录，未做增删）：

```bash
pip install "cmake>=3.18,<4.0"
pip install "ninja>=1.11.1"
pip install "pybind11>=2.13.1"
pip install lit
pip install "nanobind<3.0"
pip install numpy
pip install pytest-xdist
pip install scipy
# 实测：sglang 需要 Kunpeng kupl补丁 torch（不是 PyPI 默认包）。
# 本指南实测版本：2.9.0+kunpeng.threads32.1；将 TORCH_WHEEL 替换为实际制品路径：
export TORCH_WHEEL=<torch-wheel-path>
pip install "${TORCH_WHEEL}"

# 安装 kupl 补丁 torch 后，运行任何 python 命令（包括 prepare_gems_replay.py）前
# 必须设置 KUPL / KUTACC 前缀并将其 lib 加入动态库搜索路径，否则 import torch
# 会报 libkupl.so(.1) 找不到。按实际安装位置修改：
export KUPL_PREFIX=<kupl-install-path>
export KUTACC_PREFIX=<kutacc-install-path>
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$KUPL_PREFIX/lib:$KUTACC_PREFIX/lib:$LD_LIBRARY_PATH
```

### 1.3 验证

```bash
python - <<'PY'
import torch
print(torch.__version__, torch.get_num_threads())
# 预期：2.9.0+kunpeng.threads32.1 32
# 若 get_num_threads() 返回 1：当前不是 threads32 wheel；set_num_threads() 可能无效，见 1.4
PY
cmake --version | head -1 && ninja --version
```

### 1.4 常见报错

- `torch` 安装失败或拉到 CUDA 版：确认所用 pip 索引可用且 aarch64 环境解析到 CPU 后端；镜像源按用户环境配置。
- `nanobind` 拉到 3.x 导致后续 triton-cpu 构建不兼容：必须带版本约束 `pip install "nanobind<3.0"`。
- `torch.get_num_threads()` 返回 1，或 `torch.set_num_threads(32)` 后仍为 1：当前 torch 是旧版 Kunpeng wheel（`at::get_num_threads` 固定返回 1、setter no-op）；换用 threads32 wheel（本指南实测 `2.9.0+kunpeng.threads32.1`）。注意 threads32 wheel 的 getter 返回 32，但 setter 仍是 no-op、固定 32；启动日志应看到 `Kunpeng torch_num_threads=32`。
- `ImportError: libkupl.so.1: cannot open shared object file: No such file or directory`：打了 kupl 补丁的 torch 运行期依赖 KuPL/KuTACC 动态库。执行任何 python 命令（含 `prepare_gems_replay.py`）前先按 1.2 设置 `KUPL_PREFIX`、`KUTACC_PREFIX` 并把 `$KUPL_PREFIX/lib:$KUTACC_PREFIX/lib` 加入 `LD_LIBRARY_PATH`（第 3 节 `env.sh` 已包含）；否则 `import torch` 阶段就会失败。

## 2. llvm 编译

### 2.1 安装编译工具链（按操作系统选择）

LLVM cmake 配置需要使用 `llvm-toolset-17` 的 clang/clang++，按操作系统用 yum 安装：

```bash
# openEuler 22.03 或 Kylin：
yum install llvm-toolset-17-clang llvm-toolset-17-compiler-rt

# openEuler 24.03：
yum install clang compiler-rt
```

openEuler 24.03 安装后的 clang 路径可能与 22.03 不同；若预期的 clang 路径不存在，将 2.3 节 cmake 中两处 `-DCMAKE_C(XX)_COMPILER` 替换为 `which clang` / `which clang++` 的实际路径。

### 2.2 获取源码

```bash
cd ${WORKDIR}
git clone https://atomgit.com/openeuler/llvm-project.git -b dev_20.1.8 --depth=1
```

直接使用 `dev_20.1.8` 分支最新代码即可，无需固定到特定 commit。

### 2.3 编译与安装

```bash
cd llvm-project
mkdir build
cd build
# openEuler 22.03使用/opt/openEuler/llvm-toolset-17/root/usr/bin
# Kylin使用/opt/kylin/llvm-toolset-17/root/usr/bin
cmake -G Ninja -DCMAKE_C_COMPILER=/opt/openEuler/llvm-toolset-17/root/usr/bin/clang -DCMAKE_CXX_COMPILER=/opt/openEuler/llvm-toolset-17/root/usr/bin/clang++ -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON ../llvm -DLLVM_ENABLE_PROJECTS="mlir;llvm;clang;clang-tools-extra;lld;compiler-rt;openmp" -DLLVM_TARGETS_TO_BUILD="AArch64;NVPTX;AMDGPU" -DCMAKE_INSTALL_PREFIX=../install -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DPython3_EXECUTABLE=$(which python3) -DMLIR_INCLUDE_INTEGRATION_TESTS=ON -DLLVM_ENABLE_RTTI=ON -DBUILD_SHARED_LIBS=OFF
ninja
ninja install
# 编译安装完成后，在 Python 的 site-packages 下生成 mlir_core.pth，把 MLIR 的
# Python 绑定目录（mlir 包所在目录）注册进 sys.path；不拷贝 mlir 包本体。
# import triton 需要 import mlir；site.py 启动时会读取 .pth，run.sh 清掉
# PYTHONPATH 也不影响。
SITE_PKG=$(python3 -c "import site; print(site.getsitepackages()[0])")
echo "$(cd ../install/python_packages/mlir_core && pwd)" > "$SITE_PKG/mlir_core.pth"
```

### 2.4 验证

```bash
${WORKDIR}/llvm-project/install/bin/llvm-config --version    # 预期输出 20.1.8（对应 dev_20.1.8 分支）
python3 -c "import mlir; print(mlir.__file__)"                # 预期位于 ${WORKDIR}/llvm-project/install/python_packages/mlir_core/mlir/
```

### 2.5 常见报错

- cmake 阶段报 `clang: command not found`：确认 2.1 节安装的 clang 实际路径，替换两处 `-DCMAKE_C(XX)_COMPILER`。
- 内存不足（链接阶段 OOM）：降低并发度，改用 `ninja -j64` 分批链接。
- `import triton` 报 `No module named 'mlir'`：确认已执行 2.3 节生成 `$SITE_PKG/mlir_core.pth`（内容为 `$LLVM_INSTALL_DIR/python_packages/mlir_core` 绝对路径），且 `-DMLIR_ENABLE_BINDINGS_PYTHON=ON`、`-DPython3_EXECUTABLE` 指向同一个 Python；`run.sh` 会清掉 `PYTHONPATH`，部署环境必须用 `.pth` 注册方式。

## 3. 环境变量设置

以下为完整环境脚本（按 `${WORKDIR}` 工作区书写；换工作区目录时修改 `WORKDIR`，换 conda 安装位置时修改 `CONDA_ROOT`）。保存到工作区根目录 `${WORKDIR}/env.sh`，之后 `source ${WORKDIR}/env.sh` 即完成本节全部设置；该脚本同时包含 conda 激活、llvm/triton 变量。

```bash
#!/bin/bash

# conda 由用户自行安装；请将 CONDA_ROOT 设为实际 conda 根目录（或在外部先 source conda.sh）
export CONDA_ROOT=${CONDA_ROOT:-$HOME/miniforge3}  # 按实际 conda 安装位置调整
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate sglang_triton

export WORKDIR=${WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}

# KuPL / KuTACC：打了 kupl 补丁的 torch 运行期依赖 libkupl.so / libkutacc.so。
# 按实际安装位置修改；运行任何 python 命令（含 prepare_gems_replay.py）前都要生效。
export KUPL_PREFIX=${KUPL_PREFIX:-$WORKDIR/kupl/install}
export KUTACC_PREFIX=${KUTACC_PREFIX:-$WORKDIR/kutacc/install}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$KUPL_PREFIX/lib:$KUTACC_PREFIX/lib:/usr/lib64:/usr/lib:${LD_LIBRARY_PATH:-}

export LLVM_INSTALL_DIR=${WORKDIR}/llvm-project/install
export LLVM_INCLUDE_DIRS=$LLVM_INSTALL_DIR/include
export LLVM_LIBRARY_DIR=$LLVM_INSTALL_DIR/lib
export LLVM_SYSPATH=$LLVM_INSTALL_DIR
export PYTHONPATH=$LLVM_INSTALL_DIR/python_packages/mlir_core
export PATH=$LLVM_INSTALL_DIR/bin:$PATH
export TRITON_BUILD_WITH_CLANG_LLD=true
export TRITON_PLUGIN_DIRS=$WORKDIR/triton-cpu/triton-shared
export TRITON_CACHE_DIR=$WORKDIR/triton-cache

export TRITON_DISABLE_LINE_INFO=1
export TRITON_USE_SHARED_BACKEND=1
export LLVM_BINARY_DIR=$WORKDIR/llvm-project/install/bin
# triton-shared-opt 的构建目录带 cpython 版本后缀：按 Python版本（3.12/3.11）填写
export TRITON_SHARED_OPT_PATH=$WORKDIR/triton-cpu/python/build/cmake.linux-aarch64-cpython-3.12/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt
export TRITON_ALWAYS_COMPILE=1
export GEMS_VENDOR=kunpeng
export OMP_NUM_THREADS=32

cd ${WORKDIR}/triton-cpu
```

> 取值差异说明：来源命令清单中 `WORKDIR` 出现过两个不同值，以环境脚本实际生效的值为准（本文统一为 `${WORKDIR}`）。

### 3.1 环境变量说明

| 变量名 | 作用 | 取值或示例 | 何时必须开启 | 影响的编译/运行路径 |
|---|---|---|---|---|
| `WORKDIR` | 工作区根目录，其余变量由它派生 | `${WORKDIR}` | 必开（其余变量依赖） | 全部路径推导 |
| `LLVM_INSTALL_DIR` | llvm 安装前缀 | `${WORKDIR}/llvm-project/install` | 必开（须与第 2 节 `CMAKE_INSTALL_PREFIX` 一致） | 以下所有 llvm/triton 变量的基础 |
| `KUPL_PREFIX` | KuPL 安装前缀（打了 kupl 补丁的 torch 运行期依赖 `libkupl.so(.1)`） | `${WORKDIR}/kupl/install`（按实际安装位置） | 必开；安装 kupl 补丁 torch 后执行任何 python 命令（含 `prepare_gems_replay.py`）前必须设置 | 搭配 `LD_LIBRARY_PATH` 中的 `$KUPL_PREFIX/lib`，否则 `import torch` 报 `libkupl.so` 找不到 |
| `KUTACC_PREFIX` | KuTACC 安装前缀（`libkutacc.so`） | `${WORKDIR}/kutacc/install`（按实际安装位置） | 必开；同上 | 搭配 `LD_LIBRARY_PATH` 中的 `$KUTACC_PREFIX/lib` |
| `LD_LIBRARY_PATH` | 动态库搜索路径（conda libstdc++ 优先，其次 KuPL/KuTACC） | `$CONDA_PREFIX/lib:$KUPL_PREFIX/lib:$KUTACC_PREFIX/lib:/usr/lib64:/usr/lib` | 必开 | 缺失 KuPL/KuTACC 目录时 `import torch` 报 `libkupl.so` 找不到；`prepare_gems_replay.py` 的环境自举也会带上这两个目录 |
| `LLVM_INCLUDE_DIRS` / `LLVM_LIBRARY_DIR` | llvm 头文件/库目录 | `${LLVM_INSTALL_DIR}/include`、`/lib` | 必开 | triton-cpu 编译期定位 llvm 头与库 |
| `LLVM_SYSPATH` | llvm 系统路径 | `${LLVM_INSTALL_DIR}` | 必开 | triton 运行时定位 llvm 资源 |
| `PYTHONPATH` | （可选回退）mlir python 绑定路径 | `${LLVM_INSTALL_DIR}/python_packages/mlir_core` | 非必开：已按 2.3 节生成 `site-packages/mlir_core.pth` 时不需要；`env.sh` 中保留一份用于编译期/交互 shell（`run.sh` 会清掉它，不能依赖） | `import mlir`（编译期 MLIR pass 构建与运行期）；部署环境由 2.3 节的 `.pth` 注册承载 |
| `PATH` 前置 | llvm 工具入 PATH | `${LLVM_INSTALL_DIR}/bin:$PATH` | 必开 | 编译期调用 llvm 工具（lld 等） |
| `TRITON_BUILD_WITH_CLANG_LLD` | 用 clang+lld 构建并链接 | `true` | 必开 | triton-cpu 构建脚本的编译器/linker 选择 |
| `TRITON_PLUGIN_DIRS` | triton 后端插件目录 | `${WORKDIR}/triton-cpu/triton-shared` | 必开 | 构建期将 triton-shared 作为插件编译；运行期后端注册 |
| `TRITON_CACHE_DIR` | triton kernel 缓存目录 | `${WORKDIR}/triton-cache` | 必开（须为可写目录） | 运行期 kernel 编译缓存落盘位置 |
| `TRITON_DISABLE_LINE_INFO` | 关闭行号信息 | `1` | 默认开启（来源环境开启） | 减少 IR 体积/编译开销 |
| `TRITON_USE_SHARED_BACKEND` | 启用 triton-shared CPU 后端 | `1` | 必开 | 运行期 kernel 走 triton-shared lowering；关闭则 CPU 路径不可用 |
| `LLVM_BINARY_DIR` | llvm 可执行目录（构建脚本消费） | `${LLVM_INSTALL_DIR}/bin` | 必开 | triton-cpu 构建脚本定位 llvm 工具 |
| `TRITON_SHARED_OPT_PATH` | triton-shared-opt 可执行文件路径（按 Python 版本选 cpython 构建目录） | `${WORKDIR}/triton-cpu/python/build/cmake.linux-aarch64-cpython-${PYTHON_TAG}/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt`，`PYTHON_TAG` 由 `SGLANG_KUNPENG_PYTHON_VERSION` 决定：默认 `312`→`3.12`，设为 `311`→`3.11` | 必开（须与第 4 节构建产物路径一致） | 运行期 triton-shared 流水线调用该工具优化 IR；路径错误则 kernel 编译失败 |
| `TRITON_ALWAYS_COMPILE` | 跳过缓存强制编译 | `1` | 按需开启（调试编译问题时） | 运行期绕过 TRITON_CACHE_DIR 命中，强制重编译 |
| `GEMS_VENDOR` | FlagGems vendor 标识 | `kunpeng` | 必开（接入本集群 FlagGems 定制路径） | FlagGems 按 vendor 选择 kunpeng 定制算子实现 |
| `OMP_NUM_THREADS` | OpenMP 线程数 | `32` | 必开（按机器 CPU 配置与负载设定） | 编译期与运行期并行度 |

> **部署提示**：上表 `OMP_NUM_THREADS=32` 是独立 triton-cpu/FlagGems 开发环境的取值；sglang 正式 TP16 部署由 KuPL executor 统一管理并行度，部署默认使用 `OMP_NUM_THREADS=1`，不要再叠加 OpenMP 32 线程，否则会与 KuPL executor 超订。`TRITON_ALWAYS_COMPILE=1` 只用于调试，生产必须关闭，否则绕过 `TRITON_CACHE_DIR` 缓存。

### 3.2 sglang接入triton-cpu新增的环境变量

以下 10 个变量为 sglang 仓库合入 triton-cpu 支持后**新增/引入**的环境变量，供 sglang 接入 triton-cpu 后正确启用相关能力。

**必须写入 sglang 启动配置**：sglang 服务进程（尤其多 rank 部署）由启动脚本/config 拉起，环境继承自启动进程；仅在交互 shell 中 `export` 而不写入部署 config（如 config.sh 的 export 区）或启动前 source 的环境脚本时，服务进程内读不到这些变量，配置不会生效。

| 变量名 | 作用 | 取值或示例 | 何时必须开启 | 不开会怎样 | 影响路径 |
|---|---|---|---|---|---|
| `SGLANG_KUNPENG_CONDA_ENV` | 指定 sglang 运行所用 conda 环境路径（gems replay 编译脚本据此拼 `LD_LIBRARY_PATH`，要求该 env 含 `lib/`） | 目标 conda 环境路径，如 `<conda-env-path>` | **新增**；在目标 conda env 内运行 gems replay 工具链时必开 | 回退为脚本自身的 `sys.prefix`；当运行 python 与目标 env 不一致时会拼错库路径，编译产物加载失败 | `scripts/cpu_kunpeng/triton/prepare_gems_replay.py` |
| `SGLANG_KUNPENG_LLVM_DIR` | llvm 安装目录（同 3.1 `LLVM_INSTALL_DIR` 的值） | `${WORKDIR}/llvm-project/install` | **新增**；运行 gems replay 编译工具链时必开（脚本硬校验，缺失即退出） | `prepare_gems_replay.py` 直接报错退出，列出四个必填变量 | 同上 |
| `SGLANG_KUNPENG_TRITON_CPU_HOME` | triton-cpu 源码树根目录 | `${WORKDIR}/triton-cpu` | **新增**；同上，脚本硬校验 | 同上，报错退出 | 同上 |
| `SGLANG_KUNPENG_GEMS_CENSUS_DIR` | gems miss 普查 evidence 目录（增量编译的输入） | `${WORKDIR}/gems_census_evidence`（按实际 census 输出位置） | **新增**；跑 `incremental_compile_census.py` 时开（或用第一个位置参数代替） | 脚本提示未定位到 evidence 目录并退出 | `scripts/cpu_kunpeng/triton/incremental_compile_census.py` |
| `SGLANG_KUNPENG_KUTACC_ENV` | kutacc/毕昇编译器环境脚本路径，供编译类单测 `source` 获得 `CXX` | `${WORKDIR}/env-kutacc.sh`（编译器环境脚本，按实际路径） | **新增**；按需开启（跑 gems 编译类单测时） | 相关单测因无编译器而 skip（`test_gems_plan_key_equals.py` 等头部注释约定） | `test/srt/cpu_kunpeng/test_gems_*.py` |
| `SGLANG_KUNPENG_LLM_SO` | 显式指定 `libkunpeng_llm.so` 路径，覆盖默认探针顺序 | `<conda-env-path>/lib/python3.12/site-packages/triton/_C/libkunpeng_llm.so` | **新增**；按需开启（库不在默认探针位置时） | 运行时按探针顺序自动定位：环境变量 → 自身同级 → `<site-packages>/triton/_C/` | `python/sglang/srt/hardware_backend/cpu_kunpeng/qwen/ops.py`、`qwen36_gqa_splitkv.cpp` |
| `SGLANG_KUNPENG_GQA_SPLITKV` | GQA 注意力 split-KV 路径开关 | `0`（默认关闭；`1` 开启） | **默认关闭**；opt 测试已证实为负优化，除非重新验证有正收益，否则不要开启 | 维持原 GQA rows 整 KV 路径（当前推荐） | `qwen36_gqa_rows.cpp`、`qwen36_gqa_splitkv.cpp`、图注册 |
| `SGLANG_KUNPENG_SPLITKV_MAX_ROWS` | split-KV 每次切分的最大行数 | 整数，默认 `2`（decode 几何） | **新增**；按需调整（默认已对准 decode 几何，无需设置） | 用默认值 2 | `qwen36_gqa_splitkv.cpp` |
| `SGLANG_KUNPENG_SIGMOID_MUL_QUANT` | sigmoid_mul_quant 三合一融合算子开关 | `"false"`（默认关闭；`"true"` 开启） | **默认关闭**；opt 测试已证实会劣化，除非重新验证有正收益，否则不要开启 | 走逐算子路径（sigmoid、mul、quant 分开执行，当前推荐） | `python/sglang/srt/models/qwen3_5.py` |
| `SGLANG_KUNPENG_PYTHON_VERSION` | 部署工具与 `prepare_gems_replay.py` 选用的 Python 版本（同时决定 `TRITON_SHARED_OPT_PATH` 的 cpython 目录后缀） | 默认 `312`（3.12）；设为 `311` 使用 3.11 环境 | **按需**；仅 3.11 环境需要 | 按 3.12 校验 Python 版本并拼 `lib/python3.12/site-packages/torch/lib`；`prepare_gems_replay.py` 拼 `cmake.linux-aarch64-cpython-3.12` | `scripts/cpu_kunpeng/qwen/deploy/tools/build_kernel.py`、`check_dependencies.py`、`runtime_contract.py`、`scripts/cpu_kunpeng/triton/prepare_gems_replay.py` |
| `SGLANG_KUNPENG_SCHED_SPANS` | MTP 迭代内 scheduler Python 段相位分解插桩 | `1` 开启 | **新增**；按需开启（性能分解诊断时），常态关闭 | 插桩不生效，仅剩单个 bool 检查的零开销直通 | `python/sglang/srt/speculative/kunpeng_sched_spans.py`、`eagle_worker.py` |

### 3.3 启用 FlagGems / Triton-CPU 的 sglang 部署配置

在 sglang 部署 config（例如 `config.sh` 的 export 区）中追加以下变量。**必须写入拉起服务进程的部署 config 或启动前 source 的环境脚本**；只在交互 shell 中 `export` 不会传给多 rank 服务进程。

```bash
# 必开：FlagGems 启用 + 预编译 replay manifest（manifest 需按 3.5 准备）
export SGLANG_ENABLE_FLAGGEMS=1
export SGLANG_FLAGGEMS_REPLAY=1
export SGLANG_FLAGGEMS_REPLAY_MANIFEST=<SGLANG_ROOT>/sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/gems_replay.manifest
# 必须为 1：使用 at::parallel_for 而不是逐 op 裸 OMP fork
export SGLANG_GEMS_GRAIN_SERIAL=1
# 若进程 affinity 固定在一个 NUMA 节点，把 kernel .so/manifest 本地化到该节点
export SGLANG_TRITON_NUMA_LOCAL=1
# Triton-CPU 后端与 FlagGems vendor
export TRITON_USE_SHARED_BACKEND=1
export GEMS_VENDOR=kunpeng
export TRITON_SHARED_ENABLE_OPT_O3=1
# 实测为负优化的原生 sglang 路径：默认关闭（不要与 FlagGems 开关绑定）
export SGLANG_KUNPENG_GQA_SPLITKV=0
export SGLANG_KUNPENG_SIGMOID_MUL_QUANT=false
```

说明：

- `SGLANG_GEMS_GRAIN_SERIAL=0` 会走裸 `#pragma omp parallel for`，在 TP16 下逐 op fork/join 开销极大（实测退化到 ~838ms/token）；生产不要关闭。
- `SGLANG_GEMS_GRAIN_SERIAL=1` 下实际并行度取决于当前 torch：旧 wheel 的 `at::get_num_threads()==1` 会让 gem 路径**串行**；threads32 wheel 返回 32 后会进入 `at::parallel_for`（patched `ParallelOpenMP.h` 用 `kupl_get_num_executors()`，本部署为 33），而 native `kutacc::parallel_for` 用 32-worker egroup。支持并行域切换的实现可通过 `SGLANG_GEMS_PARALLEL_DOMAIN=1` 把 gem 路径切到 32-worker kupl egroup；不含该实现的分支忽略此变量。
- `SGLANG_TRITON_NUMA_LOCAL=1` 只有在进程 affinity 精确落在单个 NUMA 节点时才会生成本地化副本；普通开发机全核 affinity 下不生效。
- 预编译 replay 需要可用的 `gems_replay.manifest` 及其 artifacts：新部署默认**没有**这两者，必须按 3.5 / 5.1 先生成，再通过 `pack` 一并发布；已有完整 manifest+artifacts 时只需按 3.3 设置环境变量。打包部署可省略 `SGLANG_FLAGGEMS_REPLAY_MANIFEST`（默认使用 release 内路径），或显式指向打包后的 manifest。尚未生成时不要设置 `SGLANG_FLAGGEMS_REPLAY=1` 指向不存在的路径；若去掉 `SGLANG_FLAGGEMS_REPLAY*`，FlagGems 会走运行期 JIT（首次运行明显更慢）。
- `SGLANG_KUNPENG_TORCH_NUM_THREADS=32` 仅作为部署参数/日志核对，不保证改变 torch 线程数（Kunpeng wheel 的 setter 仍可能是 no-op）；以 `torch.get_num_threads()` 和启动日志 `Kunpeng torch_num_threads=32` 为准。
- `SGLANG_KUNPENG_GQA_SPLITKV` 与 `SGLANG_KUNPENG_SIGMOID_MUL_QUANT` 已被既有 opt 测试证实为**负优化**，默认必须为 `0` / `false`；

### 3.4 验证

```bash
source ${WORKDIR}/env.sh
echo $LLVM_SYSPATH                       # 预期 ${WORKDIR}/llvm-project/install
ls $TRITON_SHARED_OPT_PATH >/dev/null && echo shared-opt OK   # 第 4 节编译完成后预期 OK
python -c "import mlir; print(mlir.__file__)"                 # 2.3 节已生成 mlir_core.pth，预期 OK
python -c "import torch; print(torch.__version__, torch.get_num_threads())"  # 验证 KUPL/KUTACC 环境已生效
python -c "import triton" 2>/dev/null || echo "triton 尚未安装，见第 4 节"
```

### 3.5 新部署（无 manifest + artifacts）的启用流程

新部署默认**没有** `gems_replay.manifest` 和 `artifacts/`（二者由算子构建工具链生成，不属于 sglang 源码发布物）。要启用预编译 replay，必须先生成并随部署发布；只设置 3.3 的环境变量不够。

1. 在目标 conda 环境内准备构建工具链（首次生成需要）。必须先 `source ${WORKDIR}/env.sh` 以导出 `KUPL_PREFIX`/`KUTACC_PREFIX`（否则 `import torch` 会报找不到 `libkupl.so`，见 1.2、1.4 节）：

   ```bash
   export WORKDIR=<workdir>
   source ${WORKDIR}/env.sh
   export SGLANG_KUNPENG_CONDA_ENV=<conda-env-path>
   export SGLANG_KUNPENG_LLVM_DIR=${WORKDIR}/llvm-project/install
   export SGLANG_KUNPENG_TRITON_CPU_HOME=${WORKDIR}/triton-cpu
   export SGLANG_KUNPENG_PYTHON_VERSION=312   # 3.11 环境设为 311（env.sh 已按默认 312 处理）
   ```

2. 运行服务采集 evidence 并用 `collect_gems_targets.py` 生成 targets JSON（`prepare_gems_replay.py bootstrap` 的输入，必须先执行）。在 sglang 部署 config 中临时加入 evidence 目录（`SGLANG_*` 必须写进 config 文件）：

   ```bash
   export SGLANG_KUNPENG_STAGE_EVIDENCE_DIR=${WORKDIR}/gems_census_evidence/live
   ```

   启动服务并运行目标负载（如 1K/32K/128K 的 request/bench），使目标几何被图捕获；然后调用一次 `/server_info` 触发每个 rank 写出 `rank{N}_latest.json`：

   ```bash
   curl -s http://127.0.0.1:31086/server_info -o /dev/null   # 端口按实际 SERVER_PORT 修改
   ls ${WORKDIR}/gems_census_evidence/live/rank*_latest.json
   ```

   `rank*_latest.json` 会被后续调用覆盖；多场景采集请把每次的 `rank*_latest.json` 拷到各自子目录后再一起汇总。生成 targets JSON：

   ```bash
   cd <SGLANG_ROOT>
   python scripts/cpu_kunpeng/triton/collect_gems_targets.py \
     ${WORKDIR}/gems_census_evidence/live \
     -o ${WORKDIR}/gems_targets.json
   ```

   采集完成后把 `SGLANG_KUNPENG_STAGE_EVIDENCE_DIR` 从 config 中去掉。

3. 生成初始 manifest 与 kernel 产物。**执行 `prepare_gems_replay.py` 前必须先完成上一步生成 `gems_targets.json` 并通过 `--targets-json` 传入**；完整覆盖或新增算子按 5.1 继续扩展：

   ```bash
   cd <SGLANG_ROOT>
   python scripts/cpu_kunpeng/triton/prepare_gems_replay.py bootstrap \
     --out-dir sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts \
     --targets-json ${WORKDIR}/gems_targets.json
   ```

   默认只注册 `tensor_unary` silu / `tensor_softplus`；sigmoid、binary mul 为 opt-in（`--enable-sigmoid` / `--enable-binary-mul`）。脚本按 `SGLANG_KUNPENG_PYTHON_VERSION`（默认 312→`cpython-3.12`）选择 `TRITON_SHARED_OPT_PATH`，并按 `KUPL_PREFIX`/`KUTACC_PREFIX` 把对应 lib 目录加入 `LD_LIBRARY_PATH`。

4. 安装到部署。`pack` 会自动处理 manifest 与 artifacts：它只复制 manifest 引用的 `.so`（跳过构建缓存），把 `so=` 改写为相对 manifest 的 basename，并放到 release 内的 `app/sglang/sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts/`；`gem_plan` 加载时按 manifest 所在目录解析相对路径。`pack` 同时把 release 内 `config.sh` 的 `SGLANG_FLAGGEMS_REPLAY_MANIFEST` 指向该 manifest。若部署使用的是外部 config 且其中显式设置了该变量，请改为打包后的路径或删掉该行以使用 release 默认路径。

5. 按 3.3 追加 FlagGems/replay 环境变量并重启服务；用 profile 或 `gems_replay_stats` 确认 `triton` 命中增长、fallback 类型符合预期。没有 manifest+artifacts 时不要设置 replay；若需要 JIT 路径则去掉 `SGLANG_FLAGGEMS_REPLAY*`。

## 4. triton-cpu 和 FlagGems 编译

### 4.1 获取 triton-cpu 源码

```bash
cd ${WORKDIR}
# 首次使用需先安装 git-lfs（已安装可跳过；openEuler/Kylin 可 `yum install -y git-lfs`，
# 或 `conda install -c conda-forge git-lfs`），否则后续 `git lfs install` 会报 command not found
which git-lfs || yum install -y git-lfs
git clone https://atomgit.com/openeuler/triton-cpu.git
cd triton-cpu
git submodule init
git lfs install
git lfs pull
git submodule update
```

FlagGems 是 triton-cpu 仓库的普通子目录（非独立仓库、非 submodule），随本次 clone 一并获取；仓库唯一的 submodule 是 `third_party/sleef`。

### 4.2 编译安装 triton-cpu

```bash
cd ${WORKDIR}/triton-cpu
source ${WORKDIR}/env.sh   # 第 3 节脚本，含 conda 激活与全部变量
pip install --no-build-isolation -v -e python
```

`--no-build-isolation` 使构建直接使用 1.2 节装好的 `cmake/ninja/pybind11/nanobind`；`-e` 为可编辑安装，便于后续调试 triton-cpu 源码。

> 若安装阶段遇到 SSL 自签名证书错误（`setup.py` 下载依赖时证书校验失败），在 `${WORKDIR}/triton-cpu/python/setup.py` 文件开头（首个 import 之前）增加一行，然后重新执行上述 `pip install`：
>
> ```python
> import ssl; ssl._create_default_https_context = ssl._create_unverified_context
> ```

### 4.3 编译安装 FlagGems

FlagGems 不需要单独编译，但**必须进入其目录**以可编辑方式安装一次：

```bash
cd ${WORKDIR}/triton-cpu/FlagGems
pip install scikit-build-core
pip install --no-build-isolation -e .
```

`-e .` 安装的是当前目录（`./FlagGems`），不在该目录内执行会装错包。

### 4.4 验证

```bash
cd ${WORKDIR}/triton-cpu
python -c "import triton; print(triton.__version__)"          # triton-cpu 安装成功
python -c "import triton.language as tl; print('tl OK')"
python -c "import flaggems" 2>/dev/null || python -c "import flag_gems; print('flag_gems OK')"   # FlagGems 安装成功
ls python/build/cmake.linux-aarch64-cpython-${PYTHON_TAG}/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt && echo "shared-opt 构建产物在位"
```

预期：三条 import 均成功，`TRITON_SHARED_OPT_PATH` 指向的产物存在（`${PYTHON_TAG}` 由 `SGLANG_KUNPENG_PYTHON_VERSION` 决定：默认 3.12，设为 311 时为 3.11）。

至此 triton-cpu 与 FlagGems 均已就绪。sglang 侧无需额外编译开关；是否需要运行 prepare 工具链取决于部署是否已有 manifest+artifacts：

- **已有完整 manifest+artifacts**：按 3.3 设置 `SGLANG_FLAGGEMS_REPLAY=1` 与 `SGLANG_FLAGGEMS_REPLAY_MANIFEST=...` 直接加载预编译 replay，运行期不需要编译。
- **新部署（无 manifest+artifacts）**：按 3.5 先生成 manifest 与 artifacts，并随部署发布，再开启 replay。
- **不启用 replay**：去掉 `SGLANG_FLAGGEMS_REPLAY*`，FlagGems 运行期按需 JIT 编译并缓存到 `TRITON_CACHE_DIR`（首次运行较慢）；生产推荐预编译 replay。

`TRITON_ALWAYS_COMPILE=1` 只用于调试，生产必须关闭。
`scripts/cpu_kunpeng/triton/` 下的 `prepare_gems_replay.py` 等属于**算子覆盖与首次 manifest 生成工具链**：新部署生成初始 manifest、扩展 miss 几何或新增算子时使用；已有完整 manifest+artifacts 的日常部署不涉及。
需要启用增量能力（如 GQA split-KV、sigmoid_mul_quant 融合等）时，按 3.2 节表格将对应 `SGLANG_KUNPENG_*` 变量写入 sglang 部署 config；但已有测试表明这两项为负优化，默认应保持 `0` / `false`，仅在你重新验证有正收益后再开启。

### 4.5 常见报错

- triton 编译报找不到 llvm：核对 `LLVM_INSTALL_DIR`/`LLVM_BINARY_DIR` 是否指向第 2 节真实安装目录，并确认已 `source env.sh` 后再执行 pip install。
- `import triton` 报 `No module named 'mlir'`：确认已执行 2.3 节的 `.pth` 注册（当前解释器 `site-packages/mlir_core.pth` 内容为 `$LLVM_INSTALL_DIR/python_packages/mlir_core` 的绝对路径），且 LLVM 编译时 `-DMLIR_ENABLE_BINDINGS_PYTHON=ON`、`-DPython3_EXECUTABLE` 指向同一个 Python；未生成 `.pth` 时临时可用 `PYTHONPATH=$LLVM_INSTALL_DIR/python_packages/mlir_core`，但 `run.sh` 会清 `PYTHONPATH`，部署环境必须用 `.pth`。
- `ImportError: libkupl.so.1: cannot open shared object file: No such file or directory`：未设置 KuPL/KuTACC 环境。按 1.2 节导出 `KUPL_PREFIX`、`KUTACC_PREFIX` 并把 `$KUPL_PREFIX/lib:$KUTACC_PREFIX/lib` 加入 `LD_LIBRARY_PATH`（第 3 节 `env.sh` 已包含）；`prepare_gems_replay.py` 在 `import torch` 前也需要这两个前缀才能自举成功。
- FlagGems 安装报缺少 `scikit-build-core`：先执行 4.3 的命令；该依赖未列入 1.2 节基础清单，属 FlagGems 构建专属依赖。

## 5. 算子开发与 DFX 工具

本节面向需要扩展 gems replay 算子覆盖、做算子微基准与功能验证的开发者。全部工具位于 sglang 仓库 `scripts/cpu_kunpeng/triton/`，单测位于 `test/srt/cpu_kunpeng/`；日常部署与启用（第 1–4 节）不涉及本节内容。

### 5.1 新增 Triton 算子覆盖流程（census → 编译 → 合并 → 生效）

新增覆盖分两种接入方式，先选路径：

- **AOT replay 覆盖（本指南主线）**：适用于几何可由 `gem_plan` 的 NODE/PLAN 命中、可用 `prepare_gems_replay.py` 编译为独立 `.so` 的 Triton kernel；按下面 1–6 步执行，运行时由 `gem_plan` 查找 plan 并调用产物。
- **Python adapter / graph node 路径**：适用于动态几何、需要新 graph op 或在 adapter 中直接调用 FlagGems/Triton 的算子；除实现 kernel 外，还需要在 sglang 的 `flaggems_adapters.py`、对应的 `gems_replay` adapter 或 graph 注册表中增加节点/路径，并保证未命中时回退 native、默认配置关闭直到验证；不要绕过 `gem_plan` 的 env 门控和 fallback 统计。新增 graph 节点后同样要做数值单测、profile 命中率和 1K/32K/128K e2e 验证。


按顺序完成以下闭环（首次部署尚无 manifest+artifacts 时先按 3.5 生成初始 manifest）：

1. **运行期采集 miss 普查**。在 sglang 部署 config 中加入：

   ```bash
   export SGLANG_GEMS_MISS_CENSUS=1
   export SGLANG_KUNPENG_STAGE_EVIDENCE_DIR=${WORKDIR}/gems_census_evidence
   ```

   运行目标负载后，每个 rank 会在 evidence 目录写出 `rank{N}_latest.json`，其中记录各自缓存图捕获到的 miss 几何（`gems_miss_census`）。采集完成后记得把开关从 config 中去掉，避免常态下的额外记录开销。

2. **聚合分析**。按节点聚合缺失几何，输出频次表与 dtype/numel 分布摘要：

   ```bash
   python scripts/cpu_kunpeng/triton/analyze_miss_census.py ${WORKDIR}/gems_census_evidence
   ```

3. **增量编译**。剔除主 manifest 已覆盖的几何，只编译新增项，产物 PLAN 行追加到 `gems_replay_phase5.plan`：

   ```bash
   export SGLANG_KUNPENG_CONDA_ENV=<conda-env-path>
   export SGLANG_KUNPENG_LLVM_DIR=${WORKDIR}/llvm-project/install
   export SGLANG_KUNPENG_TRITON_CPU_HOME=${WORKDIR}/triton-cpu
   export SGLANG_KUNPENG_GEMS_CENSUS_DIR=${WORKDIR}/gems_census_evidence
   python scripts/cpu_kunpeng/triton/incremental_compile_census.py ${WORKDIR}/gems_census_evidence
   ```

   前三个变量为脚本硬校验项（见 3.2 节），缺失即报错退出；需在目标 conda env 内运行。

4. **（可选）对齐标记**。objdump 扫描新产物 kernel 符号，对纯标量代码（无向量 load/store）的 PLAN 行插入 `align=2`（元素对齐），其余保持 64B 对齐。判定只放宽、从不收紧：

   ```bash
   python scripts/cpu_kunpeng/triton/mark_scalar_align.py
   ```

5. **合并进主 manifest**。把 `gems_replay_phase5.plan` 追加进主 manifest 的标记段，操作幂等（重复执行只更新段内容，旧行保留，loader 按 key 先写优先）：

   ```bash
   python scripts/cpu_kunpeng/triton/merge_census_plan.py
   ```

   合并完成后重新执行 `pack`；`pack` 会自动复制 manifest 引用的 `.so`、改写相对路径并更新 release 内 `config.sh` 的 manifest 路径。若不通过 `pack` 发布，则需手动把 manifest 与引用的 `.so` 同步到部署目录。重启 sglang 服务后新几何即被 replay 命中。

6. **生效与验收**：确认 `gems_replay_stats` 中 triton 命中增长、fallback 类型符合预期；用 profile 对比该算子与 native 的每 replay 耗时；在固定环境/模型/请求下跑 1K/32K/128K 的 OFF/ON 对比，至少保证 1K 不回退。没有实测证据的覆盖不要默认开启，必要时保留 env 门控回退；新增 node/family 后补充对应的数值与 graph 单测。

### 5.2 工具速查

| 脚本 | 用途 | 典型用法 |
|---|---|---|
| `analyze_miss_census.py` | miss 几何聚合分析（频次 + dtype/numel 分布） | `python analyze_miss_census.py <evidence_dir> [len_min]` |
| `incremental_compile_census.py` | census 增量编译（剔除已覆盖，只编新增） | `python incremental_compile_census.py <census_evidence_dir>` |
| `mark_scalar_align.py` | 纯标量 kernel 的 align=2 标记（objdump 判定） | `python mark_scalar_align.py` |
| `merge_census_plan.py` | phase5.plan 幂等合并进主 manifest | `python merge_census_plan.py` |
| `collect_gems_targets.py` | 从服务 evidence 收集可编译的 gems replay 目标（tensor_unary/silu、tensor_softplus 等），输出 targets JSON，供 `prepare_gems_replay.py bootstrap --targets-json` 使用 | `python collect_gems_targets.py <evidence_dir> -o gems_targets.json` |
| `prepare_gems_replay.py` | 算子构建统一入口（见 5.4 子命令） | `python prepare_gems_replay.py <subcommand> ...` |
| `bench_gems_replay.py` | 基准统一入口（见 5.3 子命令） | `python bench_gems_replay.py <subcommand> ...` |
| `gems_plan_probe.cpp` | 编译生产 `gem_plan.cpp` 的 C++ 探针，供 plan key 一致性单测链接 | 由 `test_gems_plan_key_equals.py` 自动编译使用 |

### 5.3 基准工具（bench_gems_replay.py 统一入口）

`bench_gems_replay.py` 提供三个子命令：

| 子命令 | 口径 | 说明 |
|---|---|---|
| `kernels` | 微基准 | 直接对已编译回放产物 kernel `.so` 与 `at::` native 实现对测 |
| `launcher` | 生产口径微基准 | 复刻 gem_plan launcher 的调度语义，比 kernels 更接近真实执行路径 |
| `serving` | 端到端 | 对运行中的 sglang 服务做整链路基准 |

`serving` 子命令常用参数：`--host`（默认 127.0.0.1）、`--port`（默认 30001）、`--num-requests`（默认 64）、`--concurrency`（默认 16）、`--input-len`（默认 1024）、`--output-len`（默认 256）、`--rounds`（默认 3）、`--warmup`（默认 8）、`--seed`（默认 77101）、`--result-json`（结果落盘路径）。示例：

```bash
python scripts/cpu_kunpeng/triton/bench_gems_replay.py serving \
    --port 30001 --num-requests 64 --concurrency 16 \
    --input-len 1024 --output-len 256 --rounds 3 \
    --result-json ${WORKDIR}/gems_serving_bench.json
```

各子命令的完整参数以 `python bench_gems_replay.py <subcommand> --help` 及脚本头部注释为准。

### 5.4 算子开发入口（prepare_gems_replay.py 子命令）

`prepare_gems_replay.py` 是算子构建的统一入口，运行前需设置 5.1 第 3 步的四个 `SGLANG_KUNPENG_*` 契约变量并在目标 conda env 内执行；同时必须已 `source ${WORKDIR}/env.sh`（或等价导出 `KUPL_PREFIX`/`KUTACC_PREFIX` 与 `LD_LIBRARY_PATH`），否则 `import torch` 会报找不到 `libkupl.so`。**执行 `bootstrap` 前需先运行 `collect_gems_targets.py` 从服务 evidence 生成 targets JSON，并在命令中传入 `--targets-json`**（步骤见 3.5 节）。

| 子命令 | 用途 |
|---|---|
| `ops` | 完整算子构建器：census → plan → compile → verify 一条龙 |
| `bootstrap` | 初始三算子链 + manifest bootstrap；**必须先由 `collect_gems_targets.py` 生成 JSON，再以 `--targets-json <gems_targets.json>` 传入**（不传时回退到内置初始目标集，仅用于冒烟） |
| `u2-all` | 全量重编：manifest 驱动，全家族 PLAN→SRC 反解，逐位验证 |
| `brow-o3` | brow 家族全 N 变体重编批次（`TRITON_SHARED_ENABLE_OPT_O3=1`，cont_b 亦走 O3） |
| `brow-pipeline` | brow 家族重编批次（O3 + 管线调度 + unroll2） |

### 5.5 单测

**多进程通信/SHM 测试**由统一入口启动（内部为每个 rank 单独启动进程并设置 CPU 亲和，gloo rendezvous 经环境变量配置，无需 torchrun）：

```bash
bash test/srt/cpu_kunpeng/run.sh <test_name>
```

可用 `<test_name>`：`moe`、`shm`、`reduce_scatter`、`dual_allgather`、`batch_allgather`、`allreduce`、`allreduce_pack`、`all_reduce_min_int8`、`mla_alltoall`、`rdma_allgather`、`pp_comm`、`pp_bundle`、`broadcast`、`hicache`、`hicache_l1_l3`。选项经环境变量传入：`PYTHON`（python 解释器，默认 `python3`）、`CPU_PER_RANK`（每 rank 核数，默认 38）。

**gems 编译类单测**（`test/srt/cpu_kunpeng/test_gems_*.py`，如 `test_gems_plan_key_equals.py`、`test_gems_replay_graph.py`、`test_flaggems_graph_adapters.py`）需要编译器环境：先按 3.2 节设置 `SGLANG_KUNPENG_KUTACC_ENV` 并 `source` 该环境脚本获得 `CXX`，再按各文件头部注释的约定以 pytest 运行；未提供编译器时相关用例会自动 skip（`no compiler`），不算失败。

### 5.6 常见问题

- `incremental_compile_census.py` 报"未定位到 miss 普查 evidence 目录"：`SGLANG_KUNPENG_GEMS_CENSUS_DIR` 未设置且未传位置参数，二选一补上。
- 增量编译报缺 llvm/triton-cpu 路径：3.2 节四个契约变量（`SGLANG_KUNPENG_CONDA_ENV`/`LLVM_DIR`/`TRITON_CPU_HOME`/`GEMS_CENSUS_DIR`）必须在目标 conda env 内 export 后再运行工具。
- `merge_census_plan.py` 重复执行：安全，标记段幂等替换；主 manifest 中 loader 按 key 先写优先，重复 PLAN 行无害。
- serving 基准连不上服务：确认 `--port` 与 sglang 服务端口一致、服务处于 READY 状态。