# 单机、PD 控制器和节点检查共用此入口。仅 source 本文件时不读取或修改用户配置。
qwen_load_config() {
  local key
  while IFS= read -r key; do
    case "$key" in SGLANG_*|KUTACC_*|KUPL_*|QWEN_*) unset "$key" ;; esac
  done < <(compgen -e)
  unset PYTHONHOME PYTHONPATH LD_PRELOAD
  unset DEPLOY_PAYLOAD_ROOT DEPLOY_RELEASE RELEASE_ID
  # Ownership and topology must come from this invocation's configuration.
  unset DEPLOY_MODE CLUSTER_STATE_FILE CLUSTER_TOKEN
  unset DISAGGREGATION_MODE DISAGGREGATION_BOOTSTRAP_PORT DISAGGREGATION_IB_DEVICE
  unset TP_SIZE PP_SIZE EP_SIZE NNODES NODE_RANK DIST_INIT_ADDR SHM_MIB
  unset IS_PREFILL PREFILL_SWAP_KV_IN DECODE_SWAP_KV_IN

  qwen_apply_defaults
  source "$1"
  if [[ ${SGLANG_KUNPENG_QWEN4:-0} == 1 && ${TP_SIZE:-0} == 16 ]]; then
    qwen_tp16_kernel_defaults
    if [[ $KUTACC_ASYNC_LAUNCH == 1 ]]; then
      export SGLANG_KUNPENG_ASYNC_CALLER_CPU=16
    fi
  else
    unset KUTACC_EXECUTION_PROFILE
  fi
  # 异步提交独占一核，保留 32 个计算线程。
  export KUPL_EXECUTOR_COUNT="${KUPL_EXECUTOR_COUNT:-$((32 + KUTACC_ASYNC_LAUNCH))}"

  # These paths depend on the final model and site configuration.
  export SPECULATIVE_DRAFT_MODEL_PATH="${SPECULATIVE_DRAFT_MODEL_PATH:-$MODEL_PATH}"
  export PD_CONTROL_PYTHON="${PD_CONTROL_PYTHON:-$CLIENT_PYTHON}"
  # A PD controller has no local model. Its generated configs re-enter here as single.
  [[ "${DEPLOY_MODE:-single}" == single ]] || return 0
  qwen_resolve_node
}

# 通用默认值先于路径、部署模式和模型配置生效。
qwen_apply_defaults() {
  # 模型、推测解码与输入
  export QWEN_PREFIX_CACHE=0 # 单机 Qwen3.8 和 Qwen4 可在模型配置中开启。
  export SGLANG_ENABLE_MTP="${SGLANG_ENABLE_MTP:-1}" # 1启用MTP，0关闭；草稿步数由下一行设置。
  export SGLANG_SPECULATIVE_NUM_STEPS="${SGLANG_SPECULATIVE_NUM_STEPS:-3}" # 未在部署配置中指定时默认草稿3步。
  export SGLANG_KUNPENG_QWEN_VISION="${SGLANG_KUNPENG_QWEN_VISION:-1}" # 保留Qwen视觉接入能力；文本请求不会因此额外执行图像前向。
  export SGLANG_QWEN_DEFAULT_THINKING="${SGLANG_QWEN_DEFAULT_THINKING:-0}" # 0表示默认不启用thinking；沿用原模板设置。
  export TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}" # 工具调用输出按qwen3_coder格式解析，不会自动替用户执行工具。
  export ATTENTION_BACKEND="${ATTENTION_BACKEND:-kunpeng_cpu}" # 使用已验证的Kunpeng CPU attention接入路径。
  export RANDOM_SEED="${RANDOM_SEED:-77101}" # 服务随机种子，用于保持对照配置一致。

  # 容量、大页与核表
  export SGLANG_KUNPENG_MAX_CUR_LEN="${SGLANG_KUNPENG_MAX_CUR_LEN:-4096}" # 一次Prefill chunk最多4096行，不是整个请求的上下文上限。
  export SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB="${SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB:-4000}" # split 模式每 rank 总 HBW 4000 MiB，已含 SHM。
  export HBM_HUGEPAGE_MODE=ensure # ensure按现有部署工具准备所需HBW大页。
  export HBM_HUGEPAGE_MB_PER_NODE="${HBM_HUGEPAGE_MB_PER_NODE:-auto}" # auto按角色SHM、私有池及SDK窗口计算大页需求。
  export CPU_FREQ_MODE=apply # keep 保持原频率
  export CPU_FREQ_TARGET_MHZ=2000 # 计算核目标频率
  export CPU_FREQ_TOLERANCE_MHZ=20 # 允许的实测偏差
  export CPU_FREQ_RESTORE_MHZ=1550 # 本集群停服恢复值，换机请核对
  export CPU_REMAP_SAME_NUMA=0 # 保留当前固定核表；0不启用同NUMA备用核自动替换。

  # 日志与保留策略
  export LOG_LEVEL="${LOG_LEVEL:-info}" # 服务日志级别，默认info。
  export LOG_MAX_MIB="${LOG_MAX_MIB:-16}" # 单条日志流的轮转大小，单位MiB。
  export LOG_BACKUPS="${LOG_BACKUPS:-2}" # 每条轮转日志额外保留的备份份数。
  export FREQUENCY_LOG="${FREQUENCY_LOG:-summary}" # 使用频率摘要模式，不逐轮输出大量采样日志。
  export LOG_KEEP_DAYS="${LOG_KEEP_DAYS:-7}" # prune清理工具使用的历史保留天数，不会仅因设置此值立即删除文件。
  export LOG_KEEP_RUNS="${LOG_KEEP_RUNS:-5}" # prune清理工具至少保留的最近运行数。

  # PD 控制与基础运行环境
  export PD_START_TIMEOUT="${PD_START_TIMEOUT:-2400}" # PD启动等待上限，单位秒。
  export PD_STOP_TIMEOUT="${PD_STOP_TIMEOUT:-600}" # PD停止及收尾等待上限，单位秒。
  export EP_SIZE="${EP_SIZE:-1}" # 专家并行度沿用1；此稠密Qwen配方不启用专家分片。
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" # 1要求Hugging Face相关资源从本地读取。
  export KMP_AFFINITY="${KMP_AFFINITY:-disabled}" # 禁用OpenMP自身亲和绑定，避免覆盖部署核表。

  # 线程、通信与基础矩阵计算
  export KUPL_EXECUTOR_BACKEND="${KUPL_EXECUTOR_BACKEND:-pthread}" # KuPL执行器使用已验证的pthread后端。
  export KUPL_SHM_ENABLE_HUGEPAGE="${KUPL_SHM_ENABLE_HUGEPAGE:-y}" # KuPL共享窗口使用大页配方。
  export KUPL_SHM_ON_PACKAGE="${KUPL_SHM_ON_PACKAGE:-y}" # 保留当前KuPL片上共享窗口放置配方。
  export KUPL_SHM_TYPE="${KUPL_SHM_TYPE:-sls}" # 使用当前已验证的SLS共享内存通信实现。
  export KUTACC_ASYNC_LAUNCH=1 # 与 KuTACC 编译选项一致
  export KUTACC_BF16_SMALL_M_FULL_K="${KUTACC_BF16_SMALL_M_FULL_K:-1}" # 保留KuTACC小M BF16全K路径选择，具体实现由匹配SDK提供。
  export KUTACC_BF16_SMALL_OUTPUT_DOT="${KUTACC_BF16_SMALL_OUTPUT_DOT:-1}" # 保留KuTACC小输出BF16 dot路径选择。
  export MV2_COMM_WORLD_LOCAL_SIZE="${MV2_COMM_WORLD_LOCAL_SIZE:-16}" # 本机通信rank数量配方为16，不是PP4的全局64rank数量。
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" # 普通OpenMP默认1线程；计算另由KuPL及33线程配方管理。
  export OMP_PROC_BIND="${OMP_PROC_BIND:-false}" # 不让普通OpenMP重新绑定CPU，亲和性由部署核表控制。
  export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}" # 不加载用户site-packages，避免混入不匹配安装包。

  # 执行引擎、临时池与图捕获
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}" # 允许显式上下文配置覆盖模型推导值；不代表超长上下文质量已验收。
  export SGLANG_ENABLE_BINARY_LAUNCH="${SGLANG_ENABLE_BINARY_LAUNCH:-1}" # 保留当前Kunpeng二进制launch接入。
  export SGLANG_ENABLE_GRAPH_CAPTURE="${SGLANG_ENABLE_GRAPH_CAPTURE:-1}" # 开启已有显式图捕获/回放流程。
  export SGLANG_ENABLE_GRAPH_PROFILE="${SGLANG_ENABLE_GRAPH_PROFILE:-0}" # 0关闭算子profiling采集，正式性能计时不带采集。
  export SGLANG_ENABLE_HBW_POOL="${SGLANG_ENABLE_HBW_POOL:-1}" # 开启已有KunpengHBWPool资源管理。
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
  export SGLANG_KUNPENG_GDN_VERIFY_TILELANG="${SGLANG_KUNPENG_GDN_VERIFY_TILELANG:-0}" # 允许TileLang GDN验证，实际小批次仍受后面的fallback规则控制。
  export SGLANG_KUNPENG_GDN_PREFILL_TILELANG="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG:-0}" # 1=GDN prefill 改用TileLang单kernel；默认0保持C++实现。
  export SGLANG_KUNPENG_TL_OP_PRECOMPILE="${SGLANG_KUNPENG_TL_OP_PRECOMPILE:-1}" # 启动时准备所需TileLang算子，减少首请求编译影响。
  export SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS="${SGLANG_KUNPENG_TL_OP_PRECOMPILE_JOBS:-}" # 空=各算子默认并发（机器核数，不受调度器亲和mask限制）；正整数=所有TL算子共用。
  export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_TOKENS:-}" # 空=按2的幂padding桶枚举；也可填"4096"等缩小启动集合。
  export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_SEQS:-}" # 空=max_running_requests；可限制预编译的batch上界。
  export SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES="${SGLANG_KUNPENG_GDN_PREFILL_TILELANG_PRECOMPILE_MAX_SHAPES:-512}" # 预编译形状数上限，防止误配导致启动过久。
  export SGLANG_KUNPENG_GDN_VERIFY_TILELANG_FALLBACK_BATCH_SIZE="${SGLANG_KUNPENG_GDN_VERIFY_TILELANG_FALLBACK_BATCH_SIZE:-1}" # batch=1沿用已有C++ fallback选择，不强制所有batch走TileLang。
  export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/${USER:-qwen}_qwen_tilelang}" # 当前用户的TileLang编译缓存目录，重启服务可复用匹配缓存。
  export TL_PTO_THREADS="kupl"  # 可选 omp 和 kupl 线程池，其中 kupl 后端需要额外在 config.paths.sh 中配置 TL_KUPL_PREFIX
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
  export SGLANG_KUNPENG_MAMBA_STATE_DDR="${SGLANG_KUNPENG_MAMBA_STATE_DDR:-1}" # 1=Mamba主状态池(conv+SSM)放DDR，不受HBW池对--max-mamba-cache-size的限制，默认；0保持HBW。
}

# PD 子节点在读取模型配置和节点覆盖项后，按实际角色派生资源。
qwen_resolve_node() {
  local packed=0 small=0 swap=0 priority=0 shm
  case "${DISAGGREGATION_MODE:-null}" in
    prefill) IS_PREFILL=1; packed=1; small=1 ;;
    decode)  IS_PREFILL=0; swap=1 ;;
    null|'') IS_PREFILL=1
      if [[ "${SGLANG_KUNPENG_QWEN4:-0}" != 1 ]]; then
        swap=1; small=1; priority=1
      fi ;;
    *) echo 'DISAGGREGATION_MODE must be null, prefill or decode' >&2; return 2 ;;
  esac
  export IS_PREFILL
  export SERVER_HOST="${SERVER_HOST:-0.0.0.0}"
  export SGLANG_KUNPENG_MAX_SEQ_LEN="${SGLANG_KUNPENG_MAX_SEQ_LEN:-$CONTEXT_LENGTH}"
  export SGLANG_KUNPENG_MAX_SEQ_NUM="${SGLANG_KUNPENG_MAX_SEQ_NUM:-$MAX_RUNNING_REQUESTS}"
  if [[ "${SGLANG_KUNPENG_QWEN4:-0}" == 1 ]]; then
    export SGLANG_KUNPENG_MAX_REQS="$MAX_RUNNING_REQUESTS" # PLE and HC share the scheduler's slot count.
  fi

  # Use the same role as KunpengCommunicator. Only the selected window is charged.
  local shm_key=SGLANG_KUNPENG_PREFILL_SHM_SIZE_MB
  if [[ "$IS_PREFILL" == 0 ]]; then shm_key=SGLANG_KUNPENG_DECODE_SHM_SIZE_MB; fi
  shm="${!shm_key:-${SHM_MIB:-}}"
  : "${shm:?Configure $shm_key for the active role}"
  export "$shm_key=$shm"
  # Split expects the total, including SHM. KunpengHBWPool subtracts the window once.
  local total="$SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB"
  if [[ "${SGLANG_KUNPENG_SHARED_HBW_BACKING:-split}" != split ||
        "${SGLANG_KUNPENG_SHARED_HBW_TOTAL_MIB:-$total}" != "$total" ||
        "${SGLANG_KUNPENG_SHARED_HBW_SHM_PREFIX_MIB:-$shm}" != "$shm" ]]; then
    echo "Conflicting split budget. Configure SGLANG_KUNPENG_WEIGHTS_HBW_POOL_SIZE_MB and $shm_key." >&2
    return 2
  fi
  export SGLANG_KUNPENG_SHARED_HBW_BACKING=split
  export SGLANG_KUNPENG_SHARED_HBW_TOTAL_MIB="$total"
  export SGLANG_KUNPENG_SHARED_HBW_SHM_PREFIX_MIB="$shm"

  # Read previous site configs at this boundary. The public switch drives the mirrors.
  export SGLANG_KUNPENG_SWAP_KV_IN="${SGLANG_KUNPENG_SWAP_KV_IN:-${QWEN_KV_SWAP:-$swap}}"
  export SGLANG_KUNPENG_SWAP_KV_OUT="${SGLANG_KUNPENG_SWAP_KV_OUT:-0}"
  export SGLANG_KUNPENG_QWEN_SINGLE_DECODE_PRIORITY="${SGLANG_KUNPENG_QWEN_SINGLE_DECODE_PRIORITY:-$priority}"
  packed="${QWEN_PACKED_KV_HBW:-${SGLANG_KUNPENG_QWEN_PREFILL_WORKSPACE_HBM:-$packed}}"
  small="${SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBM:-$small}"
  export SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW="${SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW:-$packed}"
  export SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW="${SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW:-$small}"
  swap="$SGLANG_KUNPENG_SWAP_KV_IN"
  export SGLANG_KUNPENG_QWEN_GQA_DOUBLE_PAIR="${SGLANG_KUNPENG_QWEN_GQA_DOUBLE_PAIR:-$swap}"
  export SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE="${SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE:-$swap}"
  export SGLANG_KUNPENG_QWEN_DRAFT_RESIDENCY_V2="${SGLANG_KUNPENG_QWEN_DRAFT_RESIDENCY_V2:-$SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE}"

  local key
  for key in SGLANG_KUNPENG_SWAP_KV_IN SGLANG_KUNPENG_QWEN_PREFILL_PACKED_KV_HBW \
      SGLANG_KUNPENG_QWEN_PREFILL_SMALL_WORKSPACE_HBW SGLANG_KUNPENG_QWEN_SINGLE_DECODE_PRIORITY \
      SGLANG_KUNPENG_QWEN_GQA_DOUBLE_PAIR SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE SGLANG_KUNPENG_QWEN_DRAFT_RESIDENCY_V2; do
    case "${!key}" in 0|1) ;; *) echo "$key must be 0 or 1" >&2; return 2 ;; esac
  done
  if [[ ( "${DISAGGREGATION_MODE:-null}" == prefill && "$swap" == 1 ) || "$SGLANG_KUNPENG_SWAP_KV_OUT" != 0 ]]; then
    echo 'KV swap-in is only supported on Decode or mixed nodes. Keep SWAP_KV_OUT=0.' >&2
    return 2
  fi
  if (( SGLANG_KUNPENG_QWEN_GQA_DOUBLE_PAIR > swap || SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE > swap ||
        SGLANG_KUNPENG_QWEN_DRAFT_RESIDENCY_V2 > SGLANG_KUNPENG_QWEN_DRAFT_MIRROR_REUSE )); then
    echo 'Target/Draft mirrors require SWAP_KV_IN=1. Draft residency V2 requires DRAFT_MIRROR_REUSE=1.' >&2
    return 2
  fi
}

# Load once before forking TP ranks. Explicit model settings take precedence.
qwen_tp16_kernel_defaults() {
  local setting key kind
  export KUTACC_EXECUTION_PROFILE=qwen4_tp16
  for setting in AG=11 AQ_MODE=3 AR_ATOMIC256=1 \
      AR_GROUP=256 BA2_MODE=3 BA_MODE=1 BLOCKING=PIBS \
      DMOE_MODE=2 EP_DOWN=1 EP_GATE=1 \
      GOUT_MODE=2 HC10_MODE=5 HC10_PREPARED=1 \
      HC10_STRIDE=1 HC13_MODE=4 HC14_MODE=3 HC22=1 \
      HC3_MODE=17 HC7_MIX=6 HC7_PREPARED=6 \
      MERGE_VERIFY=1 MOE_ACTIVE=1 MOE_COMPACT=1 \
      MOE_WIDE=32 OWNER=INAP PAIR_TILE=512 PC_MODE=3 \
      PLE_ROWS=1 POST_MODE=3 QSA_PROJ_WINDOW_MODE=3 ROUTER_MODE=1 \
      RQ_MODE=4 SMALL=5 STREAM=B6G6I6Q6V6 \
      VCONV_MODE=1; do
    key="KUTACC_Q4_${setting%%=*}"
    if [[ ! -v $key ]]; then export "$key=${setting#*=}"; fi
  done

  for setting in BATCH_EOS=1 BIND=2 BUCKET=1 \
      CHAIN_IDS=1 COMMIT_TABLE=1 CPU_FUSED=1 CPU_META=1 \
      DRAFT_COLUMNS=1 DRAFT_INDEX_TP=1 DRAFT_KV=1 DRAFT_LANES=1 \
      DRAFT_PAIR=1 DRAFT_TERMS=1 EXTEND_META=1 FLAT_IDS=1 \
      LAYOUT=1 LOCAL_BRIDGE=1 META=1 \
      MOE_NOSLICE=1 MOE_TRANSPORT=1 MTP_OPT=12 PACK_CHAIN=1 \
      POLL=1 PREPARE_PAIR=1 QSA_COEFF=1 QSA_DIRECT=2 \
      QSA_GROUPED_INDEX=1 QSA_HYBRID=1 QSA_INDEX_TP=1 QSA_KV=1 \
      QSA_LOCAL_OUTPUT=1 QSA_PACKED_INDEX=1 QSA_SPLIT_INDEX=1 QSA_TWO=1 \
      QSA_WAVE=1 QSA_ZIP=1 ROPE_STABLE=1 SKIP_GQA_ROWS=1 \
      TREE_CACHE=1 VERIFY_IDS=1 VERIFY_PACK=2 VOCAB_LANES=1; do
    key="SGLANG_KUNPENG_QWEN4_${setting%%=*}"
    if [[ ! -v $key ]]; then export "$key=${setting#*=}"; fi
  done
  for kind in GROUPED SPLIT PACKED; do
    key="SGLANG_KUNPENG_QWEN4_QSA_${kind}_INDEX"
    export "KUTACC_Q4_QSA_${kind}_INDEX=${!key}"
  done
}
