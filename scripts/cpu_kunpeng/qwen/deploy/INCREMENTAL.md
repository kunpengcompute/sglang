# 增量构建与更新

适用于同一份源码下的单节点混合部署与4P+1D。新增部分只在部署工具内，不修改模型、算子或PP调度。本工程版目前完成本地流程测试；未恢复服务器实验，也未声称已通过920F原生编译或性能验证。

## 日常怎么用

固定一份开发源码路径，`config.paths.sh`填写Python、SDK及模型路径。`BUILD_CACHE_DIR`是持久CMake缓存，single和pd可以共用；不要每个实验重新复制源码或清空此缓存。默认输出根目录与旧部署隔离。

首次没有父部署时：

```bash
TOOL=/你的源码/scripts/cpu_kunpeng/qwen/deploy
CONFIG=/你的配置/config.single.sh
bash "$TOOL/run.sh" build "$CONFIG"
bash "$TOOL/run.sh" pack  "$CONFIG"
bash "$TOOL/run.sh" start "$CONFIG"
```

后续改了Python、部署工具、C++或头文件：先在配置中把`DEPLOY_DIR`改成一个新的版本输出目录，`BUILD_CACHE_DIR`保持原值，然后：

```bash
bash "$TOOL/run.sh" update "$CONFIG" --from /上次成功的部署目录
bash "$TOOL/run.sh" start  "$CONFIG"
```

`--from`指同时含`release/`、`numa_images/`、`PACKAGE.json`的部署目录，不是sglang源码目录。新发布准备好后再按原流程停旧服务、启动新服务；不支持运行中热替换DSO。

若只改并发、上下文容量、MTP、SWAP、HBW配方或部署角色，且运行库/源码未变，**不执行build、pack或update**，修改对应配置后按原入口重启。

| 改动 | 原生构建 | 发布及NUMA副本 |
|---|---|---|
| 仅运行配置 | 不需要 | 复用原部署 |
| Python或工具脚本 | 跳过CMake | 新发布只复制变化文件；重建sgl_kernel的Python链接，不复制Torch/SDK |
| C++或头文件 | CMake依赖图增量编译、链接 | 每rank只独立复制变化的原生库 |
| 新增源文件/CMake配置 | 重新configure，再由CMake判断目标 | 同上 |
| SDK、Python/Torch ABI、编译器或编译选项变化 | 使用新的BUILD_CACHE_DIR | 完整pack，不带`--from` |

源码路径不同的旧实验、手工拼接对象的历史目录不能直接冒充标准CMake缓存。若没有当前源码的可用缓存，需要首次正常build建立缓存；随后持续复用。工具不再手工拼接149个对象或猜测link命令。

## 两种部署共用什么

```bash
bash "$TOOL/run.sh" start /你的配置/config.single.sh
bash "$TOOL/run.sh" start /你的配置/config.pd.sh
```

两者共用SGLang源码、算子库、SDK和构建缓存。single是TP16×PP1；pd是P侧4节点TP16×PP4、D侧1节点TP16×PP1，Router放首P节点。HBW/SHM、packed KV、SWAP、请求数等继续由现有配置按角色展开。single默认最大运行请求数8；没有新增一套模型实现。

两个示例config默认有独立DEPLOY_DIR，避免运行状态和日志混用。跨模式也可通过`update 新配置 --from 旧模式部署目录`复用相同运行库与原生库；它不会改变资源配方或模型逻辑。

## 复用与回退规则

- 旧release、旧NUMA副本和成功结果不覆盖。新部署用硬链接复用未变化的文件，删除旧部署目录不会删除仍被新目录硬链接引用的数据。
- 每rank复用自己的原生文件，绝不让16rank合用一份新DSO。变化的DSO仍由绑定到对应NUMA的进程复制并首次读取。
- sgl_kernel的Python文件链接到新发布，避免复用了旧wrapper；删除的Python文件不残留。
- Python/SDK运行身份及外部链接依赖变化时拒绝增量复用，需完整pack。`--from`要求父子位于支持硬链接的同一文件系统。
- 构建失败保留CMake对象、缓存和日志，修复后再次build即可续编；`build --full`才主动clean-first。打包失败的新DEPLOY_DIR不用于启动，旧部署仍可回退使用。
- 不要原地编辑冻结release或NUMA文件，硬链接复用以这些文件保持不变为前提。只修改开发源码和外部config。

构建记录在新DEPLOY_DIR的`KERNEL_BUILD.json`，缓存记录在BUILD_CACHE_DIR的`BUILD_STATE.json`，两者记录工具链、输入变更和CMake日志。NUMA增量来源与变化库列表在`numa_images/images.json`，每rank回执保留复制/复用信息。
