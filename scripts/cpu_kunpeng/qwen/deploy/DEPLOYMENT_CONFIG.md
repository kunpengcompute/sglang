# Qwen3.8：同一份代码，单节点与4P+1D两种配置

先改 `config.paths.sh` 中的源码输出、模型、Python、毕昇、KuTACC、KuPL、TileLang及调频工具路径。文件内是当前集群参考值。两份部署配置共用它，不需要重复修改SDK路径。

| 入口 | 部署结构 | packed K/V | KV换入 |
|---|---|---|---|
| `config.single.sh` | 一个节点，TP16/PP1，兼做Prefill和Decode | DDR | 开启 |
| `config.pd.sh` | 四节点组成一个TP16×PP4 Prefill实例，另一个节点做TP16 Decode | P放HBW，D放DDR | P关闭，D开启 |

## 只保留两个资源开关

单节点修改：

```bash
export QWEN_PACKED_KV_HBW=0  # 0：DDR；1：HBW。并不取消packed计算或释放DDR权威KV。
export QWEN_KV_SWAP=1        # 0：关闭；1：Target双镜像＋Draft镜像复用/驻留。
```

PD按角色分别修改：

```bash
export PD_PREFILL_PACKED_KV_HBW=1
export PD_PREFILL_KV_SWAP=0
export PD_DECODE_PACKED_KV_HBW=0
export PD_DECODE_KV_SWAP=1
```

GDN/卷积持久状态、MTP检查点、权重及图资源沿用各自配方，不新增位置开关。P侧和混合部署的小Flash缓冲Q/输出/scratch仍在HBW；独立D侧保留原DDR工作区。单节点仍保留保护Target→Draft hidden的固定HBW缓冲，不能因共享图池而删除。

KV换入不是将所有层的KV常驻HBW。DDR保留权威KV，Target两对缓冲逐层轮换，Draft复用一对镜像。换出仍关闭。新增镜像会挤占图池预留，不会扩大每rank总HBW预算。

全部开关在下次启动时生效，须重建进程与捕获图，不能给运行进程热切环境变量。容量不足由原分配器/finalize报错，不静默回退DDR。packed和SWAP同时开启也要满足实际容量约束。

## 4P+1D的五节点分工

```text
Router（复用首个P节点预留CPU）
  ├─ Prefill实例：TP16 × PP4
  │    节点1：层0..19 → 节点2：层20..35 → 节点3：层36..51 → 节点4：层52..63
  └─ Decode实例：TP16 × PP1，节点5：完整64层
```

这是一个PP4 Prefill实例，不是四个独立Prefill副本。P、D通过已有PD协议交接KV及所需状态。请求发给Router。配置中的五个节点名只是配方示例，必须换成本次已申请的节点；不会由脚本自动申请或抢占节点。

每rank总HBW为4000MiB，已经包含SHM：P为384MiB，混合部署为352MiB，独立D为128MiB。混合部署服务上限为8请求；相对原C1测试配方将SHM从384减到352MiB，给增大的GDN状态/检查点及共享图区腾出32MiB，不改变350k KV池及原HBW放置。

KV总槽由同一实例所有活跃请求共享；350k池不表示8个请求各有350k空间，也不表示支持1M的全量HBW镜像。`BENCH_CONCURRENCY=1`仅是客户端默认测试并发，与服务端`MAX_RUNNING_REQUESTS=8`不同。

## 与原单个config的对应关系

原来的一个文件混放了环境路径、节点部署、算子开关及内存策略。现在同一套参数分成三层，仍交给原SGLang启动接口：

| 原单文件中的内容 | 现在的位置 | 行为 |
|---|---|---|
| 模型、Python、SDK、输出目录、调频 | config.paths.sh | 两种部署共用，换机器集中修改 |
| 节点、端口、容量、MTP、压测参数 | config.single.sh / config.pd.sh | 按部署模式选择一份；单节点现默认允许8请求 |
| 多个KV镜像及packed底层变量 | 两个高层资源开关 | 启动时自动映射为原有运行期变量 |
| 算子、线程、图、日志稳定配方 | tools/deployment_defaults.sh | 保留已有参数值，逐行注释，通常不用改 |

所有配置语句均附有行内注释。`QWEN_KV_SWAP`会同时展开Target双镜像和Draft复用等依赖；这只是部署配置翻译，没有新增一套模型调度器或算子实现。

## 构建与启动

以下在本目录执行，先准备匹配SDK、模型、Python环境及已授权节点资源：

```bash
# 单节点：从源码构建一次，再冻结应用及NUMA镜像。
bash run.sh build config.single.sh
bash run.sh pack config.single.sh
bash run.sh start config.single.sh
# 完成后：bash run.sh stop config.single.sh

# PD也使用相同入口。先在config.paths.sh的KERNEL_BUILD_RECEIPT
# 填入上面single/KERNEL_BUILD.json，可复用同一份匹配的原生构建。
bash run.sh pack config.pd.sh
bash run.sh plan config.pd.sh
bash run.sh start config.pd.sh
# 完成后：bash run.sh stop config.pd.sh
```

仅改运行配置、不改源码和SDK时，可复用完整匹配的既有release/NUMA镜像；源码变动后须选择新的部署目录重新pack。不得覆盖历史冻结release。`single`与`pd`的实例、资源记录及日志分别放在各自 `DEPLOY_DIR` 下。

新示例配置中的底层算子、线程、图执行等稳定参数集中在 `tools/deployment_defaults.sh`，通常不改。没有启用新示例格式的旧config仍使用原参数处理方式。
