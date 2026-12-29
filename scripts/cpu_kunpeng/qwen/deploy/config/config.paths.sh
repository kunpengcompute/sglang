#!/usr/bin/env bash
# 机器路径。先改本段，未使用的模型无需准备权重。
export QWEN38_27B_MODEL_PATH="$HOME/workspaces_inference/data/models/Qwen3.8-27B-w8a8" # 含 MTP 和 tokenizer
export QWEN4_35A3B_MODEL_PATH="/data-hdd/eapp/$(id -un)/models/Qwen4-35B-A3B-W8A8-Ascend" # 完整 ModelSlim 目录
export DEPLOYMENTS_BASE="$HOME/qwen_deployments" # 构建、版本、实例和日志。PD 要求五节点同路径可写。
export PYTHON="$HOME/conda_envs/qwen38_tilelang_20261125/bin/python" # 推理环境，Python 3.12 和匹配的 Torch
export CLIENT_PYTHON=/usr/bin/python3 # 部署控制用 Python 3.9+，只需要标准库
export BISHENG_ROOT=/work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng # 包含 bin/clang++ 和 lib/libomp.so
export KUTACC_PREFIX="$HOME/opt/kutacc_y100" # 本次 KuTACC 的安装目录，头文件和库须配套
export KUPL_PREFIX="$HOME/workspaces_inference/inference_work/kupl/kupl_20261125_sglang830_07c6667" # 线程与 SLS 通信
export TL_ROOT="$HOME/opt/tilelang-kunpeng" # Qwen3.8 使用带 T.sve.dot/fma 的 sve_instruction 8535e4c0 或兼容版本
export TL_KUPL_PREFIX="<hpckit>/kupl/bisheng/release"  # kupl线程池需要配置
export TL_UNIGEMM_PREFIX="/path/to/unigemm"  # TL算子配套unigemm发行包路径，包含include和lib目录
export PERF_TUNE=/work_ssd/software/performance_tune # 已授权的 root_proxy 及大页、驱动、调频脚本
export EXTRA_LIBRARY_PATH=/usr/lib64/libibverbs # 附加动态库目录，多个目录用冒号隔开

# 派生路径。普通安装无需改动，开发时保持源码目录不变以复用 CMake 缓存。
export SGLANG_SOURCE="$(cd -- "$DEPLOY_TOOLS/../../../.." && pwd)" # 编译及发布的源码
export CC="$BISHENG_ROOT/bin/clang" # C 编译器
export CXX="$BISHENG_ROOT/bin/clang++" # C++ 编译器
export COMPILER_RUNTIME_LIB="$BISHENG_ROOT/lib" # libomp 等运行库
export TVM_LIBRARY_PATH="$TL_ROOT/build/tvm" # 与 TileLang 一起编译的 TVM
export TVM_IMPORT_PYTHON_PATH="$TL_ROOT/3rdparty/tvm/python" # 与该 TVM 配套的 Python 模块
export SGLANG_KUNPENG_NOROOT_PROXY_PATH="$PERF_TUNE" # 工具查找 root_proxy 的位置
export SGLANG_ENABLE_NOROOT_USER=1 # 服务以当前用户运行，管理操作交给授权代理
export PATH="$(dirname "$CXX"):$(dirname "$PYTHON"):$PATH" # 优先使用所选编译器和解释器
export CMAKE_BIN=/usr/bin/cmake # 使用与系统模块目录配套的 CMake
export BUILD_JOBS=16 # CMake 并行编译任务数
export KERNEL_BUILD_RECEIPT="" # pack 默认为本部署的 KERNEL_BUILD.json，复用时填匹配的构建记录
