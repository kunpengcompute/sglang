#!/usr/bin/env bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/config.single.common.sh"
export QWEN_MODEL_CONFIG="$(basename -- "${BASH_SOURCE[0]}")" # 打包时保留同一模型入口
export MODEL_PATH="$QWEN38_27B_MODEL_PATH" # 主模型及附带的 Draft
export DEPLOYMENTS_ROOT="$DEPLOYMENTS_BASE/qwen38_27b" # 按模型隔离
export BUILD_CACHE_DIR="$DEPLOYMENTS_ROOT/build_cache" # 与同模型 PD 共用
export DEPLOY_DIR="$DEPLOYMENTS_ROOT/single" # 单机发布与实例根目录
export RELEASE_ID="" # 留空使用当前版本，指定目录名可启动历史版本

# 稠密模型容量
export CONTEXT_LENGTH=263168 # 单请求，可容纳 255k 输入、1k 输出及余量
export MAX_TOTAL_TOKENS=358400 # 所有活跃请求共用的 KV 槽上限
export MAX_RUNNING_REQUESTS=8 # 同时运行的请求上限

# GQA、GDN 和图内存
export SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW=0 # packed K/V 工作区留在 DDR
export SGLANG_KUNPENG_SWAP_KV_IN=1 # Target 双镜像与 Draft 增量复用，权威 KV 留在 DDR
export SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=174 # 限制混合服务图池并留出对齐空间
export SGLANG_KUNPENG_MAMBA_STATE_DDR=1 # Mamba 主状态放 DDR：HBW 池在权重和 KV 镜像之后放不下图池，前缀缓存也需要更多 slot
# export QWEN_PREFIX_CACHE=1 # 开启跨请求前缀复用（radix cache、extra_buffer 和 stride checkpoint）

# 推测解码默认开 3 步，按需取消注释后修改
# export SGLANG_ENABLE_MTP=1 # 0 关闭
# export SGLANG_SPECULATIVE_NUM_STEPS=3 # 每请求最多验证 4 行
