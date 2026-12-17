#!/usr/bin/env bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/config.single.common.sh"
export QWEN_MODEL_CONFIG="$(basename -- "${BASH_SOURCE[0]}")" # 打包时保留同一模型入口
export MODEL_PATH="$QWEN38_27B_MODEL_PATH" # 主模型及附带的 Draft
export DEPLOYMENTS_ROOT="$DEPLOYMENTS_BASE/qwen38_27b" # 按模型隔离
export BUILD_CACHE_DIR="$DEPLOYMENTS_ROOT/build_cache" # 与同模型 PD 共用
export DEPLOY_DIR="$DEPLOYMENTS_ROOT/single" # 单机发布与实例根目录
export RELEASE_ID="" # 留空使用当前版本，指定目录名可启动历史版本

# 稠密模型容量
export EP_SIZE=1 # 不切分路由专家
export SGLANG_KUNPENG_QWEN_VISION=1 # 保留原有视觉入口
export CONTEXT_LENGTH=263168 # 单请求，可容纳 255k 输入、1k 输出及余量
export MAX_TOTAL_TOKENS=358400 # 所有活跃请求共用的 KV 槽上限
export MAX_RUNNING_REQUESTS=8 # 同时运行的请求上限

# GQA、GDN 和图内存
export QWEN_PACKED_KV_HBW=0 # packed K/V 工作区留在 DDR
export QWEN_KV_SWAP=1 # Target 双镜像与 Draft 增量复用，权威 KV 留在 DDR
export SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=174 # 限制混合服务图池并留出对齐空间
export SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1 # 将推测验证中间状态放在 HBW
export SGLANG_KUNPENG_GDN_VERIFY_TILELANG=1 # 允许 TileLang，单请求沿用 C++ 回退

# 推测解码
export SGLANG_ENABLE_MTP=1 # 0 关闭
export SGLANG_SPECULATIVE_NUM_STEPS=3 # 每请求最多验证 4 行
