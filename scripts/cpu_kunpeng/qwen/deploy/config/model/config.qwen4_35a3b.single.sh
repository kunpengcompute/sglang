#!/usr/bin/env bash
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/config.single.common.sh"
export QWEN_MODEL_CONFIG="$(basename -- "${BASH_SOURCE[0]}")" # 打包时保留同一模型入口
export MODEL_PATH="$QWEN4_35A3B_MODEL_PATH" # ModelSlim 权重及配套 Draft
export DEPLOYMENTS_ROOT="$DEPLOYMENTS_BASE/qwen4_35a3b" # 与 Qwen3.8 隔离
export BUILD_CACHE_DIR="$DEPLOYMENTS_ROOT/build_cache" # 各发布版本复用 CMake 缓存
export DEPLOY_DIR="$DEPLOYMENTS_ROOT/single" # 发布与实例的固定根目录
export RELEASE_ID="" # 留空使用当前版本，指定目录名可启动历史版本

# 文本 MoE 和服务容量
export SGLANG_KUNPENG_QWEN4=1 # 启用 Qwen4 专属模型接入
export SGLANG_KUNPENG_QWEN_VISION=0 # 本版仅文本
export EP_SIZE=16 # 复用 TP16 的 16 个 rank 切分专家
export WORLD_SIZE=16 # 单机 PP1
export CONTEXT_LENGTH=17536 # 16k 输入、1k 输出及 128 行余量
export MAX_TOTAL_TOKENS=141312 # 全部活跃请求共享的 KV 槽上限
export MAX_RUNNING_REQUESTS=8 # 本版支持 1 至 8
export SGLANG_KUNPENG_MAX_REQS="$MAX_RUNNING_REQUESTS" # 后端请求槽同步调整

# 每 rank 的 HBW 与 DDR
export SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=0 # 图池按私有池剩余容量分配
export SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=0 # 仅验证中间检查点放 DDR
export QWEN_KV_SWAP=0 # 共享 DDR 直接读取，不建 GQA 换入镜像
export QWEN_PACKED_KV_HBW=0 # 不启用 Qwen3.8 大工作区
export SGLANG_KUNPENG_KV_SHARE_GROUP=4 # 主 KV 每 4 个 rank 一组
export SGLANG_KUNPENG_INDEXER_SHARE_GROUP=8 # 索引每 8 个 rank 一组
export SGLANG_KUNPENG_INDEXER_K_FP8=0 # 索引 K 保持 BF16
export SGLANG_KUNPENG_SWAP_INDEX_K_IN=0 # 索引常驻 DDR
export SGLANG_KUNPENG_SWAP_INDEX_K_BLOCKWISE=0 # 关闭分块换入

# QSA 和 GDN
export SGLANG_KUNPENG_QWEN4_PREFILL_READ_SNAPSHOT=1 # 形状和容量允许时使用临时快照
export SGLANG_KUNPENG_GDN_PREFILL_TILELANG=0 # 使用原生 Prefill
export SGLANG_KUNPENG_GDN_VERIFY_TILELANG=0 # 使用原生验证
export SGLANG_KUNPENG_GDN_VERIFY_FUSED=1 # 保留融合验证

# MTP、图捕获和调度
export SGLANG_ENABLE_MTP=1 # 本版固定开启
export SGLANG_SPECULATIVE_NUM_STEPS=3 # 每请求最多验证 4 行
export SGLANG_ENABLE_SPEC_V2=0 # EAGLE v1，关闭重叠调度
export SGLANG_KUNPENG_GRAPH_CACHE_SIZE=192 # 图缓存条目上限
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS="4,8,16,24,32" # 首次 Draft Extend 捕获，空串按实长
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD=0 # 不叠加旧 Draft 填充
export SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=0 # 不使用旧 Prefill 桶
export PREFILL_GRAPH_WARMUP_TOKENS="" # 跳过独立 Prefill 桶预热，保留启动请求
export SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS=2 # 有 Decode 等待时每两个 Prefill 批次让出一次
