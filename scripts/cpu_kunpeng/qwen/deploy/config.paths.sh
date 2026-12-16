# 共用环境路径：两份部署config都读取这里。换机器时先修改本文件。
export SGLANG_SOURCE="$(cd "$DEPLOY_TOOLS/../../../.." && pwd)" # 从源码工具目录定位SGLang根目录；start阶段会改用冻结包中的源码。
export DEPLOYMENTS_ROOT="$HOME/qwen38_deployments" # 每个版本使用独立输出目录。
export BUILD_CACHE_DIR="$DEPLOYMENTS_ROOT/build_cache" # single与pd共用持久CMake缓存；后续实验只换DEPLOY_DIR，不换本路径。
export MODEL_PATH="$HOME/models/Qwen3.8-27B-w8a8" # 模型权重、配置和Tokenizer目录；默认Draft也读取这里。
export PYTHON="$HOME/conda_envs/qwen38/bin/python" # 已安装匹配Torch、SGLang依赖及TileLang的推理Python。
export CLIENT_PYTHON=/usr/bin/python3 # 运行部署控制、HTTP客户端等标准库脚本的Python。
export BISHENG_ROOT=/work_ssd/software/HPCKit/26.0.RC1/compiler/bisheng # 毕昇编译器安装根目录，包含bin及运行库lib。
export CC="$BISHENG_ROOT/bin/clang" # 构建sgl_kernel使用的C编译器。
export CXX="$BISHENG_ROOT/bin/clang++" # 构建sgl_kernel使用的C++编译器。
export COMPILER_RUNTIME_LIB="$BISHENG_ROOT/lib" # 编译器运行库目录，包括对应版本的libomp.so。
export KUTACC_PREFIX="$HOME/opt/kutacc" # KV-major 需要配套的 KuTACC 库和头文件。
export KUPL_PREFIX="$HOME/opt/kupl" # 使用与构建版本匹配的 KuPL。
export TL_ROOT="$HOME/opt/tilelang-kunpeng" # 含 TVM 构建产物；需 tilelang-kunpeng sve_instruction 8535e4c0（gdn_prefill 依赖 T.sve.dot/T.sve.fma）。
export TVM_LIBRARY_PATH="$TL_ROOT/build/tvm" # TileLang使用的已构建TVM动态库目录。
export TVM_IMPORT_PYTHON_PATH="$TL_ROOT/3rdparty/tvm/python" # 与上述动态库配套的TVM Python源码路径。
export PERF_TUNE=/work_ssd/software/performance_tune # 已授权的root_proxy及调频、大页等管理脚本目录。
export SGLANG_KUNPENG_NOROOT_PROXY_PATH="$PERF_TUNE" # 部署工具调用非root代理时使用的目录。
export SGLANG_ENABLE_NOROOT_USER=1 # 通过已授权代理执行必要管理操作，推理服务仍以当前用户运行。
export EXTRA_LIBRARY_PATH=/usr/lib64/libibverbs # 其他动态库搜索目录；多个目录可用冒号分隔。
export PATH="$(dirname "$CXX"):$(dirname "$PYTHON"):$PATH" # 将所选编译器及Python加入子进程命令搜索路径。
export BUILD_JOBS=16 # 原生编译并行任务数，不是TP数，也不是推理线程数。
# 留空使用本DEPLOY_DIR/build生成的记录；复用构建时填写匹配的KERNEL_BUILD.json。
export KERNEL_BUILD_RECEIPT="" # 留空使用DEPLOY_DIR/KERNEL_BUILD.json；复用时填已有匹配记录的完整路径。

# 机器公共设置；恢复频率1550MHz是本集群现场值，换机器须核对。
export CPU_FREQ_MODE=apply # apply设置频率；keep保持现状，不能仅凭填写目标值认定实际频率。
export CPU_FREQ_TARGET_MHZ=2000 # 推理计算核心目标频率，单位MHz，即2GHz。
export CPU_FREQ_TOLERANCE_MHZ=20 # 采样读数允许偏离目标的幅度，单位MHz。
export CPU_FREQ_RESTORE_MHZ=1550 # 本集群停服后的恢复目标MHz；换机器须核对合适值。
