# SGLang PyInstaller 打包工具

将 SGLang 及其依赖打包为独立的目录结构，无需完整 Conda 环境即可在多节点、多 NUMA 上部署。

---

## 目录结构

```
pyinstall/
├── pyinstall.sh        # 首次全量打包脚本
├── update.sh           # 增量更新脚本（拷贝源码，不重新 PyInstaller）
├── numa_duplication.sh # 将打包产物复制为 NUMA 多副本（0~15）
└── readme.md
```

---

## 一、首次使用

### 1. 配置环境变量

在 `scripts/cpu_kunpeng/runtime/.user_env_base.sh` 中设置本机路径（文件不存在时新建）。`env.sh` 会先加载 `runtime/env_base.sh` 的默认值，再加载此覆盖文件；不要只在调用前导出路径，否则部分变量会被默认值覆盖。

| 变量 | 说明 |
|---|---|
| `HPCKIT_PATH` | HPCKit 安装路径 |
| `OpenBLAS_PATH` | OpenBLAS 安装路径 |
| `KUTACC_PATH` | kutacc 安装路径 |
| `SGLANG_PATH` | SGLang 源码根目录 |
| `CONDA_BASE_PATH` | Conda 安装路径 |
| `CONDA_ENV_NAME` | Conda 虚拟环境名称 |
| `CONDA_ENV_PATH` | Conda 虚拟环境路径 |
| `PYINSTALL_PATH` | pyinstall 脚本所在目录 |

示例：

```bash
export HPCKIT_PATH="/path/to/HPCKit_26.0.RC1/HPCKit"
export OpenBLAS_PATH="/path/to/openblas"
export KUTACC_PATH="/path/to/kutacc/kutacc-630"
export SGLANG_PATH="/path/to/sglang/sglang-0.5.11-open"
export CONDA_BASE_PATH="/path/to/conda"
export CONDA_ENV_NAME="sglang"
export CONDA_ENV_PATH="$CONDA_BASE_PATH/envs/$CONDA_ENV_NAME"
export PYINSTALL_PATH="$SGLANG_PATH/scripts/cpu_kunpeng/pyinstall"
```

### 2. 安装 PyInstaller

首次执行打包前，需要通过 pip 安装 PyInstaller：

```bash
pip install pyinstaller
```

### 3. 执行全量打包

```bash
cd scripts/cpu_kunpeng/pyinstall
bash pyinstall.sh
```

`pyinstall.sh` 会依次完成：
1. 通过 `source ../env.sh router` 加载基础配置、本地覆盖文件与工具链/Conda 环境
2. 生成 `sglang_server.spec`（包括依赖的 `.so` 库、数据文件、hidden-import）
3. 自动修改 spec 将 `sglang`/`sgl_kernel` 移出 PYZ（确保更新时可直接替换源码）
4. 执行 `pyinstaller` 全量打包
5. 自动执行 `numa_duplication.sh` 生成 NUMA 多副本

打包产物位于 `dist/sglang_server_tp0` ~ `dist/sglang_server_tp15`，可直接执行：

```bash
./dist/sglang_server_tp0/sglang_server
```

---

## 二、后续源码更新

代码更新已集成到 `scripts/cpu_kunpeng/runtime/launch_cluster.sh` 启动流程中（经顶层 `launch.sh` 分发调用）。当环境变量 `SGLANG_ENABLE_BINARY_LAUNCH=1` 时，每次调用 `launch.sh <role>` 都会自动执行增量更新：

```bash
# 启动 prefill/decode 节点时，自动先更新打包产物中的源码
export SGLANG_ENABLE_BINARY_LAUNCH=1
bash launch.sh native
```

`runtime/launch_cluster.sh` 中的自动更新逻辑（`bash ./pyinstall/update.sh`）会直接拷贝最新源码覆盖各 NUMA 副本的 `_internal` 目录，**无需重新执行 PyInstaller**，速度远快于全量打包。

也可以手动执行增量更新。与全量打包不同，`update.sh` 不会自行加载 `env.sh`，需先在同一 shell 中加载环境：

```bash
cd scripts/cpu_kunpeng/pyinstall
source ../env.sh router

# 更新所有（sglang + sgl_kernel + torch）
bash update.sh

# 选择更新 sglang（公共依赖库仍按变更检测更新）
bash update.sh sglang

# 选择更新 sgl_kernel（公共依赖库仍按变更检测更新）
bash update.sh kernel
```

> **注意**：增量更新并非仅替换 `.py`。默认模式更新 `sglang`、`sgl_kernel`、`torch` 目录及 torch 的 dist-info；各模式还会按变更检测更新 KUTACC/KUPL 动态库，启用 KUCCL 时也会更新其库和包装模块。新增依赖或打包资源变化仍需重新全量打包。更新前应停止使用这些产物的服务，避免运行中替换依赖。

---

## 三、依赖更新与 NUMA 副本重置

当依赖库（如 `torch`、`triton`、`sgl_kernel` 的 `_internal` 目录中除 `.py` 外的 `.so` 文件等）发生变化时，需按以下步骤处理：

### 1. 重新全量打包 or 手动更新 tp0

- 执行 `pyinstall.sh` 全量打包即可自动覆盖所有副本。
- 或仅手动替换 `dist/sglang_server_tp0/_internal/` 中的依赖文件。

### 2. 执行 NUMA 副本复制

全量打包会先清理旧 `dist`，再自动复制；手动更新 tp0 后，不能直接在已有副本上重复运行复制脚本。脚本使用 `cp -r`，目标目录已存在时会把 tp0 嵌套复制到目标下，原有 `_internal` 仍然保留旧文件。

手动重新分发前，先停止使用这些副本的服务。在 `scripts/cpu_kunpeng/pyinstall` 目录确认更新后的 tp0 已就绪，且没有待重命名的 `dist/sglang_server`，然后将旧 tp1～tp15 移到独立备份目录，再复制：

```bash
test -d dist/sglang_server_tp0 || exit 1
test ! -e dist/sglang_server || exit 1
backup_dir="$(mktemp -d ./numa-backup.XXXXXX)" || exit 1
for i in $(seq 1 15); do
    replica="dist/sglang_server_tp$i"
    if [ -e "$replica" ]; then
        mv "$replica" "$backup_dir/" || exit 1
    fi
done
bash numa_duplication.sh
```

该流程保留 tp0 作为复制源，旧副本留在 `$backup_dir` 指向的备份目录中（可用 `echo "$backup_dir"` 查看路径）。确认重新启动正常后，再按需处理备份。若 `dist/sglang_server` 仍存在，请先核对打包产物状态，或重新全量打包，不要混用两套源目录。

> `pyinstall.sh` 末尾已自动调用 `numa_duplication.sh`，全量打包后无需手动执行。

---

## 四、使用场景速查

| 场景 | 操作 | 耗时 |
|---|---|---|
| 首次部署 | 配置 `runtime/.user_env_base.sh` → `bash pyinstall.sh` | 较长 |
| 修改了 `.py` 源码 | 直接调用 `launch.sh`（自动增量更新）或 `bash update.sh` | 较短 |
| 新增/升级了 pip 依赖 | `bash pyinstall.sh` 全量打包 | 较长 |
| 只想重新分发 NUMA 副本 | 停止服务、备份旧副本，再按第三节复制 | 较短 |

---

## 五、注意事项

- `pyinstall.sh` 会将 Conda 环境中的标准库完整复制到 `_internal` 中，确保打包产物可在无标准库的目标机器上运行。
- `update.sh` 直接拷贝源码替换所有 NUMA 副本的 `_internal/sglang` 和 `_internal/sgl_kernel`，不重新编译 `.pyc`，因此速度极快。
- 如果新增了 Python 依赖（`hidden-import` 或 `.so` 库），需要同步更新 `pyinstall.sh` 中的 `--add-binary` 和 `--hidden-import` 参数，然后执行全量打包。
- `numa_duplication.sh` 的副本数量固定为 16 个（tp0 ~ tp15），如需调整，可手动修改脚本中的 `seq` 范围。