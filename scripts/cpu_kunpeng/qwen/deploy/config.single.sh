# 单节点混合部署：同一实例完成Prefill和Decode。
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/config.paths.sh" # 读取同目录的共用路径及机器设置。
export QWEN_DEPLOY_CONFIG=1 # 使用精简配置；run.sh会补齐内部稳定参数，并展开下面两个资源开关。
export DEPLOY_MODE=single # 启动单节点生命周期；同一服务同时执行Prefill和Decode。
export DEPLOY_DIR="$DEPLOYMENTS_ROOT/single" # 本模式的冻结包、NUMA镜像、实例记录和日志目录。
export TP_SIZE=16 # 16个TP进程；当前608核机器配方为每rank使用32个计算核。
export PP_SIZE=1 # 无跨节点流水线；单节点负责完整模型层。
export NNODES=1 # 本实例使用1个物理节点。
export NODE_RANK=0 # 节点编号从0开始；单节点只有0。
export DISAGGREGATION_MODE=null # 不启用P/D分离协议；不能将完整服务伪装为decode角色。
unset SGLANG_PP_LAYER_PARTITION # 单节点自动使用完整层数，清除可能继承的PP分层配置。

# 服务端口：同机多实例需同时换这三个端口和DEPLOY_DIR。
export SERVER_HOST=0.0.0.0 # HTTP服务监听本机全部网卡；客户端使用本机实际IP访问。
export SERVER_PORT=31086 # 客户端发请求的HTTP端口；工具还可能使用其+10000派生端口。
export DIST_PORT=29986 # SGLang内部进程通信端口，与HTTP及rendezvous端口分开。
export DIST_INIT_ADDR=127.0.0.1:29987 # 本机16个rank初始化分布式组的rendezvous地址。

# 容量：KV池为实例内所有请求共享；context应覆盖输入、输出与内部余量。
export CONTEXT_LENGTH=263168 # 单请求上下文上限，单位token；覆盖255k输入、1k输出及内部余量。
export MAX_TOTAL_TOKENS=358400 # 350×1024个KV总槽，由所有活跃请求共享，不是每请求各350k。
export MAX_RUNNING_REQUESTS=8 # 服务允许最多8个同时运行请求；run.sh默认同步后端序列槽容量。
export SGLANG_ENABLE_MTP=1 # MTP总开关：1启用、0关闭；关闭时下一行步数不生效。
export SGLANG_SPECULATIVE_NUM_STEPS=3 # MTP草稿步数；每请求Target验证最多4行，8请求最多32行。
export SHM_MIB=256 # 每 rank 的 4000 MiB 中，通信占 256 MiB，私有池占 3744 MiB。
export SGLANG_KUNPENG_GRAPH_HBW_CAP_MIB=174 # 混合模式的图池上限，另留对齐空间。

# 只控制packed K/V是否占HBW；0仍在DDR分配，打包计算没有关闭。
export QWEN_PACKED_KV_HBW=0 # packed K/V在DDR；Q、输出、scratch仍按混合部署配方放HBW。
# 1同时开启Target双镜像与Draft镜像复用；0关闭它们，权威KV始终在DDR。
export QWEN_KV_SWAP=1 # 开启KV换入及相关镜像复用；换出保持关闭，改0需重启服务。
# GDN/卷积状态、检查点、小Flash缓冲及图放置沿用已验证的单节点HBW配方。

# 使用run.sh bench时的默认请求；此处不会限制服务可接收的其他长度。
export BENCH_INPUT_TOKENS=16384 # run.sh bench默认每请求输入16k；不改变服务端上下文容量。
export BENCH_OUTPUT_TOKENS=1024 # run.sh bench默认每请求生成1k输出token。
export BENCH_CONCURRENCY=1 # 仅压测客户端默认并发；与上面的服务上限8独立，可按需改为8。
export BENCH_WARMUP_TOKENS=16 # 每个压测场景先做同输入长度、16输出的短预热，再正式计时。
