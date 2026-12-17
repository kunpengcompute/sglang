# 内部默认值。日常只需维护 config/ 里的路径、部署模式和模型配置。

# 模型、推测解码与输入
export SGLANG_ENABLE_MTP="${SGLANG_ENABLE_MTP:-1}" # 1启用MTP，0关闭；草稿步数由下一行设置。
export SGLANG_SPECULATIVE_NUM_STEPS="${SGLANG_SPECULATIVE_NUM_STEPS:-3}" # 未在部署配置中指定时默认草稿3步。
export SPECULATIVE_DRAFT_MODEL_PATH="${SPECULATIVE_DRAFT_MODEL_PATH:-$MODEL_PATH}" # Draft默认读取MODEL_PATH下的配套权重，可显式指定其他匹配路径。
export SGLANG_KUNPENG_QWEN_VISION="${SGLANG_KUNPENG_QWEN_VISION:-1}" # 保留Qwen视觉接入能力；文本请求不会因此额外执行图像前向。
export SGLANG_QWEN_DEFAULT_THINKING="${SGLANG_QWEN_DEFAULT_THINKING:-0}" # 0表示默认不启用thinking；沿用原模板设置。
export TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}" # 工具调用输出按qwen3_coder格式解析，不会自动替用户执行工具。
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-kunpeng_cpu}" # 使用已验证的Kunpeng CPU attention接入路径。
export RANDOM_SEED="${RANDOM_SEED:-77101}" # 服务随机种子，用于保持对照配置一致。

# 容量、大页与核表
export SGLANG_KUNPENG_MAX_CUR_LEN="${SGLANG_KUNPENG_MAX_CUR_LEN:-4096}" # 一次Prefill chunk最多4096行，不是整个请求的上下文上限。
export SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB=4000 # 当前配方每rank总HBW4000MiB，已包含SHM；不是权重单独可用4000MiB。
export HBM_HUGEPAGE_MODE="${HBM_HUGEPAGE_MODE:-ensure}" # ensure按现有部署工具准备所需HBW大页。
export HBM_HUGEPAGE_MB_PER_NODE="${HBM_HUGEPAGE_MB_PER_NODE:-auto}" # auto按角色SHM、私有池及SDK窗口计算大页需求。
export CPU_REMAP_SAME_NUMA="${CPU_REMAP_SAME_NUMA:-0}" # 保留当前固定核表；0不启用同NUMA备用核自动替换。

# 日志与保留策略
export LOG_LEVEL="${LOG_LEVEL:-info}" # 服务日志级别，默认info。
export LOG_MAX_MIB="${LOG_MAX_MIB:-16}" # 单条日志流的轮转大小，单位MiB。
export LOG_BACKUPS="${LOG_BACKUPS:-2}" # 每条轮转日志额外保留的备份份数。
export FREQUENCY_LOG="${FREQUENCY_LOG:-summary}" # 使用频率摘要模式，不逐轮输出大量采样日志。
export LOG_KEEP_DAYS="${LOG_KEEP_DAYS:-7}" # prune清理工具使用的历史保留天数，不会仅因设置此值立即删除文件。
export LOG_KEEP_RUNS="${LOG_KEEP_RUNS:-5}" # prune清理工具至少保留的最近运行数。

# PD 控制与基础运行环境
export PD_CONTROL_PYTHON="${PD_CONTROL_PYTHON:-$CLIENT_PYTHON}" # PD控制器使用标准库Python，默认与CLIENT_PYTHON相同。
export PD_START_TIMEOUT="${PD_START_TIMEOUT:-2400}" # PD启动等待上限，单位秒。
export PD_STOP_TIMEOUT="${PD_STOP_TIMEOUT:-600}" # PD停止及收尾等待上限，单位秒。
export EP_SIZE="${EP_SIZE:-1}" # 专家并行度沿用1；此稠密Qwen配方不启用专家分片。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" # 1要求Hugging Face相关资源从本地读取。
export KMP_AFFINITY="${KMP_AFFINITY:-disabled}" # 禁用OpenMP自身亲和绑定，避免覆盖部署核表。

# 线程、通信与基础矩阵计算
export KUPL_EXECUTOR_BACKEND="${KUPL_EXECUTOR_BACKEND:-pthread}" # KuPL执行器使用已验证的pthread后端。
export KUPL_EXECUTOR_COUNT="${KUPL_EXECUTOR_COUNT:-32}" # 每rank的KuPL执行器配方为32，与计算线程配方对应。
export KUPL_SHM_ENABLE_HUGEPAGE="${KUPL_SHM_ENABLE_HUGEPAGE:-y}" # KuPL共享窗口使用大页配方。
export KUPL_SHM_ON_PACKAGE="${KUPL_SHM_ON_PACKAGE:-y}" # 保留当前KuPL片上共享窗口放置配方。
export KUPL_SHM_TYPE="${KUPL_SHM_TYPE:-sls}" # 使用当前已验证的SLS共享内存通信实现。
export KUTACC_ASYNC_LAUNCH="${KUTACC_ASYNC_LAUNCH:-0}" # 0保留当前同步launch方式，不引入新的异步提交时序。
export KUTACC_BF16_SMALL_M_FULL_K="${KUTACC_BF16_SMALL_M_FULL_K:-1}" # 保留KuTACC小M BF16全K路径选择，具体实现由匹配SDK提供。
export KUTACC_BF16_SMALL_OUTPUT_DOT="${KUTACC_BF16_SMALL_OUTPUT_DOT:-1}" # 保留KuTACC小输出BF16 dot路径选择。
export MV2_COMM_WORLD_LOCAL_SIZE="${MV2_COMM_WORLD_LOCAL_SIZE:-16}" # 本机通信rank数量配方为16，不是PP4的全局64rank数量。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" # 普通OpenMP默认1线程；计算另由KuPL及32线程配方管理。
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}" # 不让普通OpenMP重新绑定CPU，亲和性由部署核表控制。
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}" # 不加载用户site-packages，避免混入不匹配安装包。

# 执行引擎、临时池与图捕获
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}" # 允许显式上下文配置覆盖模型推导值；不代表超长上下文质量已验收。
export SGLANG_ENABLE_BINARY_LAUNCH="${SGLANG_ENABLE_BINARY_LAUNCH:-1}" # 保留当前Kunpeng二进制launch接入。
export SGLANG_ENABLE_GRAPH_CAPTURE="${SGLANG_ENABLE_GRAPH_CAPTURE:-1}" # 开启已有显式图捕获/回放流程。
export SGLANG_ENABLE_GRAPH_PROFILE="${SGLANG_ENABLE_GRAPH_PROFILE:-0}" # 0关闭算子profiling采集，正式性能计时不带采集。
export SGLANG_ENABLE_HBW_POOL="${SGLANG_ENABLE_HBW_POOL:-1}" # 开启已有KunpengHBWPool资源管理。
export SGLANG_ENABLE_HBW_SWAP="${SGLANG_ENABLE_HBW_SWAP:-0}" # 保留旧全局配方值0；Qwen的KV换入由下方SWAP_KV_IN单独控制。
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}" # 健康检查不额外触发生成请求。
export SGLANG_ENABLE_NUMA_DUPLICATION="${SGLANG_ENABLE_NUMA_DUPLICATION:-0}" # 关闭旧内部NUMA复制标志；部署包仍会生成16份NUMA原生库副本。
export SGLANG_ENABLE_TORCH_COMPILE="${SGLANG_ENABLE_TORCH_COMPILE:-0}" # 不使用torch.compile，保留现有Kunpeng显式图路径。
export SGLANG_KUNPENG_COLLECTIVE_MAX_TOKENS="${SGLANG_KUNPENG_COLLECTIVE_MAX_TOKENS:-4096}" # 集合通信缓冲按最多4096个token行准备，不是KV缓存容量。
export SGLANG_KUNPENG_DISABLE_MLA_ALL2ALL="${SGLANG_KUNPENG_DISABLE_MLA_ALL2ALL:-1}" # 禁用该Qwen配方不使用的MLA all-to-all初始化。
export SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH="${SGLANG_KUNPENG_ENABLE_PREFILL_GRAPH:-1}" # 开启现有Prefill显式图接入。
export SGLANG_KUNPENG_EXTEND_POWER_2_PADDING="${SGLANG_KUNPENG_EXTEND_POWER_2_PADDING:-1}" # Prefill按2次幂分桶，复用任意有效长度的图。
export SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS="${SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS:-64}" # 最小桶64；最大4096，真实KV/GDN长度不变。
export PREFILL_GRAPH_WARMUP_TOKENS="${PREFILL_GRAPH_WARMUP_TOKENS-64,128,256,512,1024,2048,4096}" # 默认预热全部桶。可指定升序子集，例如 4096，设为空则跳过。
export SGLANG_KUNPENG_ENABLE_SHM_FENCE="${SGLANG_KUNPENG_ENABLE_SHM_FENCE:-0}" # 保留当前关闭额外SHM fence的配方，不改变通信提交顺序。
export SGLANG_KUNPENG_GRAPH_CACHE_SIZE="${SGLANG_KUNPENG_GRAPH_CACHE_SIZE:-40}" # 最多保留40个缓存图条目，不是预先计算40份最大图峰值之和。
export SGLANG_KUNPENG_GRAPH_LOG_REPLAY="${SGLANG_KUNPENG_GRAPH_LOG_REPLAY:-0}" # 0不逐次打印回放日志，减少日志扰动。

# 线性注意力、TileLang 和 Draft
export SGLANG_KUNPENG_GDN_VERIFY_FUSED="${SGLANG_KUNPENG_GDN_VERIFY_FUSED:-1}" # 保留已有融合GDN验证路径。
export SGLANG_KUNPENG_GDN_VERIFY_TILELANG="${SGLANG_KUNPENG_GDN_VERIFY_TILELANG:-1}" # 允许TileLang GDN验证，实际小批次仍受后面的fallback规则控制。
export SGLANG_KUNPENG_GDN_PREFILL_TILELANG="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG:-0}" # 1=GDN prefill 改用TileLang单kernel；默认0保持C++实现。
export SGLANG_KUNPENG_TL_OP_PRECOMPILE="${SGLANG_KUNPENG_TL_OP_PRECOMPILE:-1}" # 启动时准备所需TileLang算子，减少首请求编译影响。
export SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS="${SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS:-}" # 空=各算子默认并发（机器核数，不受调度器亲和mask限制）；正整数=所有TL算子共用。
export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS:-}" # 空=按2的幂padding桶枚举；也可填"4096"等缩小启动集合。
export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS:-}" # 空=max_running_requests；可限制预编译的batch上界。
export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES:-512}" # 预编译形状数上限，防止误配导致启动过久。
export SGLANG_KUNPENG_GDN_VERIFY_TILELANG_FALLBACK_BATCH_SIZE="${SGLANG_KUNPENG_GDN_VERIFY_TILELANG_FALLBACK_BATCH_SIZE:-1}" # batch=1沿用已有C++ fallback选择，不强制所有batch走TileLang。
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/${USER:-qwen}_qwen_tilelang}" # 当前用户的TileLang编译缓存目录，重启服务可复用匹配缓存。
export SGLANG_KUNPENG_QWEN_DRAFT_GRAPH_CAPTURE="${SGLANG_KUNPENG_QWEN_DRAFT_GRAPH_CAPTURE:-1}" # 开启已有Draft显式图捕获。
export SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD="${SGLANG_KUNPENG_QWEN_DRAFT_EXTEND_PAD:-1}" # 保留Draft Extend的既有padding配方。

# HBW 放置及 Qwen3.8 GQA
export SGLANG_KUNPENG_HBW_ALLOW_DDR_FALLBACK="${SGLANG_KUNPENG_HBW_ALLOW_DDR_FALLBACK:-0}" # 0禁止HBW分配失败后静默回退DDR。
export SGLANG_KUNPENG_HBW_LOG_PLACEMENT="${SGLANG_KUNPENG_HBW_LOG_PLACEMENT:-0}" # 0不额外输出大量HBW放置日志。
export SGLANG_KUNPENG_QWEN="${SGLANG_KUNPENG_QWEN:-1}" # 使能Qwen专用接入，不改变其他模型的默认配置。
export SGLANG_KUNPENG_QWEN_PREFILL_BACKEND="${SGLANG_KUNPENG_QWEN_PREFILL_BACKEND:-kutacc}" # Prefill使用当前KuTACC算子实现。
export SGLANG_KUNPENG_QWEN_PREFILL_GEMM_ROWS="${SGLANG_KUNPENG_QWEN_PREFILL_GEMM_ROWS:-512}" # 保留512行的Prefill投影GEMM处理配方。
export SGLANG_KUNPENG_QWEN_SHARED_PREFILL_KV="${SGLANG_KUNPENG_QWEN_SHARED_PREFILL_KV:-1}" # 使用现有跨层共享Prefill packed K/V工作区。
export KUTACC_FLASH_QUERY_ROWS="${KUTACC_FLASH_QUERY_ROWS:-256}" # 沿用已验Prefill Q宏块；匹配本版本KuTACC。
export SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR="${SGLANG_KUNPENG_QWEN_PREFILL_KV_MAJOR:-1}" # 满4096行且长历史时使用8k HBW stage，首块/尾块保留原Flash。
export SGLANG_KUNPENG_QWEN_C2_INTEGRATED="${SGLANG_KUNPENG_QWEN_C2_INTEGRATED:-1}" # 沿用GDN公共准备与双ZA路线。
export SGLANG_KUNPENG_QWEN_GQA_READOUT_FUSED="${SGLANG_KUNPENG_QWEN_GQA_READOUT_FUSED:-1}" # QK读出融合scale/max，不增加持久缓冲。
export SGLANG_KUNPENG_QWEN_PREFILL_META_FAST="${SGLANG_KUNPENG_QWEN_PREFILL_META_FAST:-1}" # 同一replay共享已验证Prefill metadata。
export SGLANG_KUNPENG_QWEN_PREFILL_HIERARCHICAL_READY="${SGLANG_KUNPENG_QWEN_PREFILL_HIERARCHICAL_READY:-1}" # 只对M4096使用已验分层就绪路线，Decode保留原分支。

# 传输、运行库及进程设置
export SGLANG_KUNPENG_RDMA_ALLGATHER="${SGLANG_KUNPENG_RDMA_ALLGATHER:-0}" # 保留当前关闭此RDMA all-gather分支的配方。
export SGLANG_KUNPENG_SWAP_EXPERT="${SGLANG_KUNPENG_SWAP_EXPERT:-0}" # 不启用专家权重换入换出。
export SGLANG_KUNPENG_SWAP_KV_BLOCKWISE="${SGLANG_KUNPENG_SWAP_KV_BLOCKWISE:-0}" # Qwen使用物理页镜像，关闭另一种compact blockwise模式。
export SGLANG_KUNPENG_TORCH_NUM_THREADS="${SGLANG_KUNPENG_TORCH_NUM_THREADS:-32}" # Kunpeng计算线程配方为每rank32，不是服务最大请求数。
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}" # 按当前部署核表绑定CPU。
export SGLANG_USE_CPU_920F="${SGLANG_USE_CPU_920F:-1}" # 选择920F CPU后端。
export SGLANG_USE_CPU_ENGINE="${SGLANG_USE_CPU_ENGINE:-1}" # 使用已有CPU执行引擎。
export SGLANG_USE_MODELSCOPE="${SGLANG_USE_MODELSCOPE:-0}" # 0不在线通过ModelScope加载；模型使用MODEL_PATH本地目录。
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}" # 禁用Torch编译器自动接管，配合显式图执行。
export TORCH_USE_KUPL="${TORCH_USE_KUPL:-1}" # 使用匹配的KuPL运行环境。
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" # Transformers只读取本地模型资源。
export WORLD_SIZE="${WORLD_SIZE:-1}" # 本地配方默认值1；PP节点子配置会按已有流程覆盖所需全局规模。

# 矩阵、GDN、归一化和 GQA 的细粒度实现
export KUTACC_INT8_LARGE_M_MACRO_M96="${KUTACC_INT8_LARGE_M_MACRO_M96:-1}" # 保留已验证的大M INT8宏块M96选择，不新增tiling搜索。
export SGLANG_KUNPENG_QWEN_GDN_NORM_REDUCE_KEEP_SILU="${SGLANG_KUNPENG_QWEN_GDN_NORM_REDUCE_KEEP_SILU:-1}" # 保留GDN Norm归约与已激活SiLU输入的优化路径。
export SGLANG_KUNPENG_QWEN_GDN_NORM_VECTOR_WIDTH="${SGLANG_KUNPENG_QWEN_GDN_NORM_VECTOR_WIDTH:-4}" # 上述Norm路径的向量处理宽度配方为4。
export SGLANG_KUNPENG_QWEN_AR_SMALLROW_COPY="${SGLANG_KUNPENG_QWEN_AR_SMALLROW_COPY:-1}" # 启用已有小行数all-reduce前后专用pack/unpack路径。
export SGLANG_KUNPENG_QWEN_GDN_HEAD_PARALLEL="${SGLANG_KUNPENG_QWEN_GDN_HEAD_PARALLEL:-1}" # 允许符合条件的GDN按head并行路线；小batch未必命中。
export SGLANG_KUNPENG_QWEN_GDN_POSTCONV_STRIDED="${SGLANG_KUNPENG_QWEN_GDN_POSTCONV_STRIDED:-1}" # 允许卷积后的GDN数据使用已有stride布局路线。
export SGLANG_KUNPENG_QWEN_GDN_CONV_REQUEST_PARALLEL="${SGLANG_KUNPENG_QWEN_GDN_CONV_REQUEST_PARALLEL:-1}" # 允许符合批次条件的卷积请求并行实现。
export SGLANG_KUNPENG_QWEN_GDN_SPLIT_TYPED="${SGLANG_KUNPENG_QWEN_GDN_SPLIT_TYPED:-1}" # 保留GDN分支按既有精度类型拆分的实现。
export SGLANG_KUNPENG_QWEN_NORM_FULL_OCCUPANCY_ROWGROUPS="${SGLANG_KUNPENG_QWEN_NORM_FULL_OCCUPANCY_ROWGROUPS:-1}" # 保留Norm满核占用行分组路线。
export SGLANG_KUNPENG_QWEN_NORM_PARTIAL_OCCUPANCY_ROWGROUPS="${SGLANG_KUNPENG_QWEN_NORM_PARTIAL_OCCUPANCY_ROWGROUPS:-1}" # 保留Norm部分占用场景的行分组路线。
export SGLANG_KUNPENG_QWEN_GQA_ORDERED_EXP="${SGLANG_KUNPENG_QWEN_GQA_ORDERED_EXP:-1}" # 保留短query GQA的既有有序指数计算路线。

# 映射与状态存储
export SGLANG_KUNPENG_SDMA_THRESHOLD="${SGLANG_KUNPENG_SDMA_THRESHOLD:-5}" # 传给SDMA初始化的硬件阈值配方为5；不作为时间或容量单位。
export SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP="${SGLANG_KUNPENG_HBW_BIND_BEFORE_MMAP:-1}" # HBW映射沿用先绑定再mmap的已验证分配顺序。
export SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW="${SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW:-1}" # Qwen3.8 默认在 HBW 保留验证快照，Qwen4 配置可覆盖。

# 根据真实 PD 角色派生工作区、换入与镜像开关
case "${DISAGGREGATION_MODE:-null}" in # 按真实服务角色分派；PD子节点的本地DEPLOY_MODE也会叫single。
  prefill) _qwen_role=prefill ;; # 识别独立Prefill角色。
  decode) _qwen_role=decode ;; # 识别独立Decode角色。
  null|'') # 未启用分离协议时，继续区分PD总控和真正混合服务。
    if [[ "$DEPLOY_MODE" == pd ]]; then _qwen_role=prefill; else _qwen_role=mixed; fi ;; # PD总控只生成子配置；真正混合服务使用mixed配方。
  *) echo 'DISAGGREGATION_MODE must be null, prefill or decode' >&2; return 2 ;; # 拒绝未支持的角色名，避免错误分配资源。
esac # 结束当前角色选择。
case "$_qwen_role" in # 选择内部默认值，显式用户开关仍在后续优先生效。
  mixed)   _qwen_packed=0; _qwen_swap=1; _qwen_small=1; _qwen_single=1 ;; # 混合：packed在DDR，开SWAP，小缓冲HBW，启用单节点图保护。
  prefill) _qwen_packed=1; _qwen_swap=0; _qwen_small=1; _qwen_single=0 ;; # P：packed在HBW、关SWAP，小缓冲HBW，不启用混合服务标记。
  decode)  _qwen_packed=0; _qwen_swap=1; _qwen_small=0; _qwen_single=0 ;; # D：packed在DDR、开SWAP，小缓冲沿用DDR，不启用混合标记。
esac # 结束当前角色选择。
if [[ "${SGLANG_KUNPENG_QWEN4:-0}" == 1 ]]; then
  # QSA has its own graph-owned scratch and an HC hidden-state bridge.
  _qwen_small=0
  _qwen_single=0
fi
export QWEN_PACKED_KV_HBW="${QWEN_PACKED_KV_HBW:-$_qwen_packed}" # 用户开关；未指定时按角色取默认packed工作区位置。
export QWEN_KV_SWAP="${QWEN_KV_SWAP:-$_qwen_swap}" # 用户开关；未指定时按角色取默认KV换入策略。
for _qwen_value in "$QWEN_PACKED_KV_HBW" "$QWEN_KV_SWAP"; do # 仅在启动时检查两个用户资源开关，不增加逐token检查。
  case "$_qwen_value" in 0|1) ;; *) echo 'QWEN_PACKED_KV_HBW and QWEN_KV_SWAP must be 0 or 1' >&2; return 2 ;; esac # 开关仅接受0或1，其他值报错。
done # 结束开关值检查。
if [[ "$_qwen_role" == prefill && "$QWEN_KV_SWAP" == 1 ]]; then # 当前配方只在D或混合服务启用KV换入。
  echo 'Prefill role keeps KV swap disabled; enable it on Decode or mixed service' >&2 # 打印错误配置原因。
  return 2 # 停止错误配置的启动。
fi # 结束当前角色条件分支。
export IS_PREFILL=1 # 资源角色默认为含Prefill；下面仅独立Decode改为0。
if [[ "$_qwen_role" == decode ]]; then export IS_PREFILL=0; fi # 仅独立D侧资源角色设为0；混合服务仍为1。
export SGLANG_KUNPENG_QWEN_SINGLE_DECODE_PRIORITY="$_qwen_single" # 内部派生的混合部署策略标记，用户不必单独填写。
export SGLANG_KUNPENG_QWEN_PREFILL_WORKSPACE_HBM="$QWEN_PACKED_KV_HBW" # 将packed开关映射到已有工作区参数；P/混合的小缓冲另保持HBW。
export SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBM="$_qwen_small" # 保留各角色小工作区位置：P/混合为HBW，独立D沿用DDR。
export SGLANG_KUNPENG_SWAP_KV_IN="$QWEN_KV_SWAP" # 将统一SWAP开关交给原SwapManager。
export SGLANG_KUNPENG_SWAP_KV_OUT=0 # 始终关闭异步换出，DDR仍保存权威KV。
export SGLANG_KUNPENG_QWEN_GQA_DOUBLE_PAIR="$QWEN_KV_SWAP" # 随SWAP一起启停Target双K/V镜像缓冲。
export SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE="$QWEN_KV_SWAP" # 随SWAP一起启停Draft镜像复用。
export SGLANG_KUNPENG_QWEN_DRAFT_RESIDENCY_V2="$QWEN_KV_SWAP" # 随SWAP一起启停既有Draft驻留V2。
unset _qwen_role _qwen_packed _qwen_swap _qwen_small _qwen_single _qwen_value # 清除内部临时变量，不传给推理进程。
