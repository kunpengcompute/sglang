#!/usr/bin/env bash
export QWEN_CONFIG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" # 随外部配置目录移动
source "$QWEN_CONFIG_ROOT/config.paths.sh" # 模型及 SDK 路径

# 单节点混合服务
# 下列覆盖示例按需取消注释并调整。
# export KUPL_EXECUTOR_COUNT=32    # 每 rank 的 KuPL 工作线程
# export CPU_FREQ_MODE=keep        # 默认 apply，目标 2000 MHz，恢复 1550 MHz
# export HBM_HUGEPAGE_MODE=check   # 默认 ensure，仅检查时改为 check
export DEPLOY_MODE=single # 本地同时处理 Prefill 和 Decode
export TP_SIZE=16 # 每个 CPU NUMA 一个进程
export PP_SIZE=1 # 单机执行全部层
export NNODES=1 # 本服务占用的节点数
export NODE_RANK=0 # 唯一节点的编号
export DISAGGREGATION_MODE=null # 无 PD 交接协议
unset SGLANG_PP_LAYER_PARTITION # 防止继承其他服务的 PP 分层
export SERVER_HOST=0.0.0.0 # HTTP 监听地址，按机器访问策略修改
export SERVER_PORT=31086 # 请求入口
export DIST_PORT=29986 # 本机分布式通信
export DIST_INIT_ADDR=127.0.0.1:29987 # 进程组初始化地址

# 每个 rank 的 HBW 总预算 4000 MiB，含一份通信窗口。
export SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB=256 # 混合服务 IS_PREFILL=1，只使用一个通信窗口

# 公共框架
export SGLANG_KUNPENG_QWEN_INTERLEAVE_FIRST_DECODE=0 # 首轮优先，与按块穿插互斥
export SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS=0 # 0 沿用默认调度，模型可覆盖

# 仅影响 bench 客户端
export BENCH_INPUT_TOKENS=16384 # 每条输入长度
export BENCH_OUTPUT_TOKENS=1024 # 每条正式输出长度
export BENCH_CONCURRENCY=1 # 不超过服务并发上限
export BENCH_WARMUP_TOKENS=16 # 同输入形状预热时的输出长度
