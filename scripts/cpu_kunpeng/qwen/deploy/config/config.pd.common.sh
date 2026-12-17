#!/usr/bin/env bash
export QWEN_CONFIG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" # 供发布工具定位外部配置
source "$QWEN_CONFIG_ROOT/config.paths.sh" # 五节点须可读取同一套环境
export QWEN_DEPLOY_CONFIG=1 # 启用精简配置翻译，底层优化参数由内部默认文件补齐。
export DEPLOY_MODE=pd # 由集群控制器编排P、D和Router，请求发给Router。
export QWEN_PREFIX_CACHE=0 # 本版关闭跨请求前缀缓存，PD 两侧按原有协议交接状态
export SGLANG_ENABLE_GRAPH_CAPTURE=1 # 启用计算图
export SGLANG_ENABLE_GRAPH_PROFILE=0 # 正式测试不采集
export HBM_HUGEPAGE_MODE=ensure # 在各节点按角色检查及准备大页
export CPU_FREQ_MODE=apply # keep 保持原频率
export CPU_FREQ_TARGET_MHZ=2000 # 计算核目标频率
export CPU_FREQ_TOLERANCE_MHZ=20 # 允许的实测偏差
export CPU_FREQ_RESTORE_MHZ=1550 # 本集群恢复值，换机请核对

# 节点名称仅作示例，部署前请替换为已实际分配的五台机器。
export PD_NODE_HOSTS="cn22401 cn22402 cn22403 cn22404 cn22405" # 前四台用于 Prefill，最后一台用于 Decode
export PD_ADVERTISE_HOSTS="" # 通告地址留空时用节点名，也可按相同顺序填5个可路由IP。
export PD_ROUTER_NODE="${PD_NODE_HOSTS%% *}" # 将Router放在首个P节点的预留CPU上，不另占第6节点。
export PD_PREFILL_NODES=4 # P侧物理节点数为4，本配置把它们组成一个PP4实例。
export PD_PREFILL_TP_SIZE=16 # 每个P阶段16个TP rank，合计 64 个全局 rank。
export PD_PREFILL_PP_SIZE=4 # Prefill流水线分为4个阶段，按层序传递hidden/residual。
export PD_PREFILL_NNODES=4 # 一个P实例占4节点，与PP_SIZE一致。
export PD_DECODE_NODES=1 # D侧物理节点数为1。
export PD_DECODE_TP_SIZE=16 # Decode在本节点做TP16。
export PD_DECODE_PP_SIZE=1 # Decode不做跨节点流水线。
export PD_DECODE_NNODES=1 # 一个D实例占1节点。

# SSH须已信任节点指纹。IB与网卡名按实际机器调整。
export PD_SSH_USER="$(id -un)" # SSH到计算节点的账户，同事机器上换为其实际账户。
export PD_SSH_OPTIONS="-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10" # 非交互、校验已信任指纹，连接超时10秒。
export PD_IB_DEVICE=roceroh0 # RDMA设备名，按目标机器实际设备填写。
export PD_NET_INTERFACE=enp26s0f0 # Gloo等控制通信使用的网卡名，须与目标节点一致。
export PD_ROUTER_CPUS=586,607 # 当前608核核表中留给Router的CPU，与推理计算核分开。
export PD_ROUTER_PORT=30000 # 用户调用Router的HTTP端口。
export PD_ROUTER_METRICS_PORT=30010 # Router指标端口，与请求端口分开。
export SERVER_PORT=31086 # P、D后端HTTP端口，不同节点可使用相同端口。
export DIST_PORT=29986 # 各实例初始化分布式通信时使用的端口。
export DISAGGREGATION_BOOTSTRAP_PORT=9001 # P/D建立KV及状态交接连接所用的bootstrap端口。
