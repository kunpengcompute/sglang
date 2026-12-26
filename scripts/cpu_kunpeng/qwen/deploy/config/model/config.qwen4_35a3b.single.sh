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
export CONTEXT_LENGTH=1048704 # 1M 总上下文（1023K 输入 + 1K 输出），另留 128 个槽
export MAX_TOTAL_TOKENS=1056768 # 共享 KV 池，1M 加 8192 个预留槽
export MAX_RUNNING_REQUESTS=8 # 本版支持 1 至 8

# 每 rank 的 HBW 与 DDR
export SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=0 # 图池按私有池剩余容量分配
export SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW=1 # 活动状态与卷积使用 HBW，四步 SSM 存入 DDR
export SGLANG_KUNPENG_MAMBA_STATE_DDR=0 # Mamba 主状态保持 HBW，与验证快照一致
export SGLANG_KUNPENG_SWAP_KV_IN=0 # 共享 DDR 直接读取，不建 GQA 换入镜像
export SGLANG_KUNPENG_KV_SHARE_GROUP=4 # 主 KV 每 4 个 rank 一组
export SGLANG_KUNPENG_INDEXER_SHARE_GROUP=4 # 索引与主 KV 保持同组
export SGLANG_KUNPENG_INDEXER_K_FP8=0 # 索引 K 保持 BF16
export SGLANG_KUNPENG_SWAP_INDEX_K_IN=0 # 索引常驻 DDR
export SGLANG_KUNPENG_SWAP_INDEX_K_BLOCKWISE=0 # 关闭分块换入

# QSA 和 GDN
export SGLANG_KUNPENG_QWEN4_PREFILL_READ_SNAPSHOT=1 # 形状和容量允许时使用临时快照
export SGLANG_KUNPENG_GDN_VERIFY_TILELANG=0 # 使用原生验证

# MTP、图捕获和调度
export SGLANG_ENABLE_MTP=1 # 本版固定开启
export SGLANG_SPECULATIVE_NUM_STEPS=3 # 每请求最多验证 4 行
export SGLANG_ENABLE_SPEC_V2=0 # EAGLE v1，关闭重叠调度
export SGLANG_KUNPENG_GRAPH_CACHE_SIZE=192 # 图缓存条目上限
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_BUCKETS="4,8,16,24,32" # 首次 Draft Extend 捕获，空串按实长
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD=0 # 不叠加旧 Draft 填充
export SGLANG_KUNPENG_EXTEND_POWER_2_PADDING=1 # 使用公共 Prefill 二次幂补齐
export SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS=32
export PREFILL_GRAPH_WARMUP_TOKENS="32,64,128,256,512,1024,2048,4096"
export SGLANG_KUNPENG_QWEN_INTERLEAVE_CHUNKS=2 # 有 Decode 等待时每两个 Prefill 批次让出一次

# 单机前缀树及 MTP。每 4096 输入行保存两次状态。
export QWEN_PREFIX_CACHE=1
export SGLANG_KUNPENG_QWEN_GDN_TRANSPOSE=4
export SGLANG_Q4_IDLE_GEN2=1
export KUTACC_FUSEDMOE_TILEBUF=6144
export KUTACC_INT8_LARGE_M_MACRO_M96=1
