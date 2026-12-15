# 4P+1D：4个节点组成一个TP16×PP4的Prefill实例，另1节点做TP16 Decode。
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/config.paths.sh" # 共用模型、SDK、Python及调频路径。
export QWEN_DEPLOY_CONFIG=1 # 启用精简配置翻译，底层优化参数由内部默认文件补齐。
export DEPLOY_MODE=pd # 由集群控制器编排P、D和Router；请求发给Router。
export DEPLOY_DIR="$DEPLOYMENTS_ROOT/pd" # 本模式的冻结包、镜像与运行输出根目录。
export PD_CLUSTER_DIR="$DEPLOY_DIR/cluster" # 保存每轮五节点计划、子配置及集群状态。
export CONTEXT_LENGTH=263168 # P、D单请求上下文上限，单位token；与共享KV总槽是两个概念。
export SGLANG_ENABLE_MTP=1 # MTP总开关：1启用、0关闭，P和D采用一致设置。
export SGLANG_SPECULATIVE_NUM_STEPS=3 # MTP=3；一条请求的Target验证最多包含4行。

# 节点名仅作配方示例：替换为本次已申请的5个节点，前4P、最后1D。
export PD_NODE_HOSTS="cn22401 cn22402 cn22403 cn22404 cn22405" # 示例：已获授权的5个节点，前4P、最后1D。
export PD_ADVERTISE_HOSTS="" # 通告地址留空时用节点名；也可按相同顺序填5个可路由IP。
export PD_ROUTER_NODE="${PD_NODE_HOSTS%% *}" # 将Router放在首个P节点的预留CPU上，不另占第6节点。
export PD_PREFILL_NODES=4 # P侧物理节点数为4；本配置把它们组成一个PP4实例。
export PD_PREFILL_TP_SIZE=16 # 每个P阶段16个TP rank，并非跨4节点做TP64。
export PD_PREFILL_PP_SIZE=4 # Prefill流水线分为4个阶段，按层序传递hidden/residual。
export PD_PREFILL_NNODES=4 # 一个P实例占4节点，与PP_SIZE一致。
export PD_PREFILL_LAYER_PARTITION=19,16,16,13 # 沿用已验PP分层；4阶段各4个GQA层，合计64层。
export PD_DECODE_NODES=1 # D侧物理节点数为1。
export PD_DECODE_TP_SIZE=16 # Decode在本节点做TP16。
export PD_DECODE_PP_SIZE=1 # Decode不做跨节点流水线。
export PD_DECODE_NNODES=1 # 一个D实例占1节点。
export PD_DECODE_LAYER_PARTITION="" # PP1不单独指定层数，使用完整64层。

# SSH须已信任节点指纹。IB与网卡名按实际机器调整。
export PD_SSH_USER="$(id -un)" # SSH到计算节点的账户；同事机器上换为其实际账户。
export PD_SSH_OPTIONS="-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10" # 非交互、校验已信任指纹，连接超时10秒。
export PD_IB_DEVICE=roceroh0 # RDMA设备名，按目标机器实际设备填写。
export PD_NET_INTERFACE=enp26s0f0 # Gloo等控制通信使用的网卡名，须与目标节点一致。
export PD_ROUTER_CPUS=586,607 # 当前608核核表中留给Router的CPU；不是推理计算核。
export PD_ROUTER_PORT=30000 # 用户调用Router的HTTP端口。
export PD_ROUTER_METRICS_PORT=30010 # Router指标端口，与请求端口分开。
export SERVER_PORT=31086 # P、D后端HTTP端口；不同节点可使用相同端口。
export DIST_PORT=29986 # 各实例初始化分布式通信时使用的端口。
export DISAGGREGATION_BOOTSTRAP_PORT=9001 # P/D建立KV及状态交接连接所用的bootstrap端口。

# P、D独立容量及通信预算；每rank总HBW均4000MiB，SHM已包含在内。
export PD_PREFILL_MAX_RUNNING_REQUESTS=32 # P实例允许的活跃请求上限，不表示32个chunk同时计算。
export PD_PREFILL_MAX_SEQ_NUM=32 # P后端预留的序列槽容量，与请求上限对应。
export PD_PREFILL_MAX_TOTAL_TOKENS=524544 # P实例所有活跃请求共享的KV总槽，不是每请求容量。
export PD_PREFILL_SHARED_HBW_SHM_MIB=384 # P每rank通信区MiB，包含在4000MiB总预算中。
export PD_PREFILL_GRAPH_HBW_CAP_MIB=384 # P 的图池容量（MiB），Target 和 Draft 使用原有图池机制。
export PD_DECODE_MAX_RUNNING_REQUESTS=8 # D实例最多8个活跃请求；超出的请求进入排队。
export PD_DECODE_MAX_SEQ_NUM=8 # D后端序列槽容量，与活跃请求上限对应。
export PD_DECODE_MAX_TOTAL_TOKENS=358400 # D实例共享350k KV总槽，开启镜像时也据此预留HBW。
export PD_DECODE_SHARED_HBW_SHM_MIB=128 # D每rank通信区MiB；其余HBW用于权重、状态、镜像和图。
export PD_DECODE_GRAPH_HBW_CAP_MIB=174 # D共享图有效容量MiB，另有最多2MiB地址对齐余量。
export PD_DECODE_PRE_ALLOCATE_REQUESTS=2 # 8运行请求加2个额外槽；含哨兵共11个状态槽，不限制传输并发为2。
export PD_DECODE_GRAPH_MAX_REQUESTS=8 # D图算子允许的请求维度上限，不是预先捕获8张图。
export PD_DECODE_GRAPH_MAX_TOKENS=128 # D图算子总token行上限；MTP3且8请求时Verify通常最多32行。

# P优先packed工作区，D优先KV镜像；0表示packed缓冲在DDR，不是取消打包。
export PD_PREFILL_PACKED_KV_HBW=1 # P的packed K/V工作区放HBW；改0则放DDR，仍执行打包。
export PD_PREFILL_KV_SWAP=0 # P不使用Decode KV换入镜像，保持关闭。
export PD_DECODE_PACKED_KV_HBW=0 # D的Prefill专用工作区保留DDR，HBW优先用于镜像。
export PD_DECODE_KV_SWAP=1 # D统一开启Target双镜像与Draft复用；改0时这些功能一起关闭。
# 默认HBW状态、权重、图及其他小缓冲不另加用户开关。
