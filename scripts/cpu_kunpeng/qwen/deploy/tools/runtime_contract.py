"""One runtime environment and an external-library contract for build/run."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


def python_tag():
    version = os.environ.get('SGLANG_KUNPENG_PYTHON_VERSION', '312').strip()
    if version == '311':
        return '3.11'
    if version in ('', '312'):
        return '3.12'
    raise ValueError('SGLANG_KUNPENG_PYTHON_VERSION 只能为 311 或 312')


def mtp_settings(env=None):
    env = os.environ if env is None else env
    enabled = env.get('SGLANG_ENABLE_MTP')
    if enabled not in ('0', '1'):
        raise ValueError('SGLANG_ENABLE_MTP只能为0或1')
    steps = int(env.get('SGLANG_SPECULATIVE_NUM_STEPS', '3')) if enabled == '1' else 0
    if enabled == '1' and steps < 1:
        raise ValueError('开启MTP时SGLANG_SPECULATIVE_NUM_STEPS必须为正整数')
    if env.get("SGLANG_KUNPENG_QWEN4") == "1":
        if steps != 3 or env.get("SGLANG_ENABLE_SPEC_V2") != "0" or env.get("EP_SIZE") != "16":
            raise ValueError("Qwen4 single-node deployment requires EP16 and MTP3 with overlap disabled")
    return {'mtp': int(enabled), 'mtp_steps': steps,
            'speculative_algorithm': 'EAGLE' if steps else None,
            'speculative_eagle_topk': 1 if steps else None,
            'speculative_num_draft_tokens': steps + 1 if steps else None}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


KERNEL_SOURCE_DIRS = ('sgl-kernel/csrc', 'sgl-kernel/include', 'sgl-kernel/python')


def kernel_source_files(source):
    source = Path(source)
    return {
        str(path.relative_to(source)): sha256(path)
        for directory in KERNEL_SOURCE_DIRS
        for path in sorted((source / directory).rglob('*'))
        if path.is_file() and '__pycache__' not in path.parts
        and path.suffix not in ('.pyc', '.pyo', '.so')
        and '.so.' not in path.name and path.name != '.DS_Store'
    }


def verify_kernel_source(source, build):
    expected = build.get('native_source_files', build.get('source_files'))
    if expected is not None:
        # Python wrappers are copied from the current source during packaging;
        # changing them does not invalidate an unchanged C++ binary.
        expected = {k:v for k,v in expected.items() if not k.startswith('sgl-kernel/python/')}
        current = native_source_files(source)
        changed = sorted(name for name in expected.keys() | current.keys()
                         if expected.get(name) != current.get(name))
    else:
        # Older receipts can reuse a clean kernel tree across Python-only commits.
        if not build.get('source_commit'):
            raise RuntimeError('旧构建缺少编译输入记录，请先执行build建立缓存')
        if any('sgl-kernel/' in line for line in build.get('source_dirty_status', '').splitlines()):
            raise RuntimeError('旧构建记录含未提交的算子改动，无法核对产物；请重新执行run.sh build')
        changed = []
        for args in (['diff', '--name-only', build['source_commit']],
                     ['ls-files', '--others', '--exclude-standard']):
            changed += subprocess.check_output(
                ['git', '-C', str(source), *args, '--', *KERNEL_SOURCE_DIRS], text=True
            ).splitlines()
        changed = sorted(set(changed))
    if changed:
        raise RuntimeError('算子编译输入已变化，请重新执行run.sh build；变更文件：\n'
                           + '\n'.join(changed))


def native_source_files(source):
    # The CPU entrypoint and its cmake/ includes live under csrc/cpu.
    return {k:v for k,v in kernel_source_files(source).items()
            if not k.startswith('sgl-kernel/python/')}


def check_qwen4_sdk(env):
    if env.get("SGLANG_KUNPENG_QWEN4") == "1":
        header = Path(env["KUTACC_PREFIX"]) / "include/kutacc.h"
        if not header.is_file() or "KUTACC_FEATURE_SPARSE_QK_16X256" not in header.read_text():
            raise RuntimeError("Qwen4 requires matching KuTACC headers and libkutacc.so with sparse QK")
        for name in (
            "kutacc_gdn_sme.h", "kutacc_sparse_pv.h", "kutacc_shared_expert.h",
            "kutacc_hc_tiles.h", "kutacc_moe_merge.h", "kutacc_conv_verify.h",
        ):
            if not (header.parent / name).is_file():
                raise RuntimeError(f"Qwen4 optimized profile requires {header.parent / name}")


def environment(dependencies_only=False):
    required = ['PYTHON', 'KUTACC_PREFIX', 'KUPL_PREFIX']
    if not dependencies_only:
        required += ['SGLANG_SOURCE', 'MODEL_PATH']
    if os.environ.get('SGLANG_KUNPENG_GDN_VERIFY_TILELANG') == '1':
        required.append('TL_ROOT')
    for key in required:
        if not os.environ.get(key) or '请填写' in os.environ[key]:
            raise ValueError('先填写配置：' + key)
    paths = [Path(os.environ['PYTHON']),
             Path(os.environ['KUTACC_PREFIX']) / 'lib/libkutacc.so',
             Path(os.environ['KUPL_PREFIX']) / 'lib/libkupl.so']
    if not dependencies_only:
        paths += [Path(os.environ['SGLANG_SOURCE']) / 'python/sglang',
                  Path(os.environ['MODEL_PATH']) / 'config.json',
                  Path(os.environ['TILING_FILE']), Path(os.environ['CHAT_TEMPLATE'])]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    check_qwen4_sdk(os.environ)
    vendor = Path(os.environ['PYTHON']).parent.parent
    kit = Path(os.environ.get('DEPLOY_PAYLOAD_ROOT', os.environ['DEPLOY_TOOLS']))
    if (kit / 'RUNTIME_LOCK.json').is_file():
        for key, relative in [('SGLANG_SOURCE', 'app/sglang'), ('KERNEL_PACKAGE_ROOT', 'app/kernel')]:
            if Path(os.environ[key]).resolve() != (kit / relative).resolve():
                raise ValueError('部署包必须使用包内应用：' + key)
    env = dict(os.environ)
    env['PYTHONPATH'] = ':'.join(p for p in [os.environ['SGLANG_SOURCE'] + '/python',
        os.environ.get('KERNEL_PACKAGE_ROOT', ''),
        os.environ.get('TL_ROOT', '') if env.get('SGLANG_KUNPENG_GDN_VERIFY_TILELANG') == '1' else ''] if p)
    env['LD_LIBRARY_PATH'] = ':'.join(p for p in [os.environ['KUTACC_PREFIX'] + '/lib',
        os.environ['KUPL_PREFIX'] + '/lib', str(vendor / 'lib'),
        str(vendor / f'lib/python{python_tag()}/site-packages/torch/lib'),
        env.get('TVM_LIBRARY_PATH', '') if env.get('SGLANG_KUNPENG_GDN_VERIFY_TILELANG') == '1' else '',
        os.environ.get('COMPILER_RUNTIME_LIB', ''),
        os.environ.get('EXTRA_LIBRARY_PATH', ''), '/usr/lib64', '/lib64'] if p)
    env['LD_PRELOAD'] = os.environ['KUTACC_PREFIX'] + '/lib/libkutacc.so'
    return env


def snapshot(env, dependencies, load_modules=True):
    """Probe the selected interpreter, including actual loaded library paths."""
    code = '''import os,sys,sysconfig,platform,json,importlib.metadata as md,site,importlib.machinery as machinery
from pathlib import Path
sys.path.extend(p for p in site.getsitepackages() if p not in sys.path)
names=['torch','transformers','tokenizers','safetensors','numpy','fastapi','uvicorn','pyzmq','msgspec']
versions={}
for name in names:
    try: versions[name]=md.version(name)
    except md.PackageNotFoundError: versions[name]=None
if os.environ.get('SGLANG_KUNPENG_GDN_VERIFY_TILELANG') == '1':
    import setuptools  # TVM needs its distutils shim under Python 3.12 / -S.
    import tilelang,tilelang.language as T,tvm
    if not hasattr(T,'sve'): raise RuntimeError('TileLang lacks Kunpeng T.sve support')
    if not all(hasattr(T.sve,name) for name in ('dot','fma')):
        raise RuntimeError('TileLang lacks T.sve.dot/T.sve.fma required by gdn_prefill; need tilelang-kunpeng sve_instruction 8535e4c0 or newer')
    versions.update(tilelang=tilelang.__version__,tvm=tvm.__version__)
imports={}
for name in ('torch','sgl_kernel','sglang'):
    spec=machinery.PathFinder.find_spec(name,sys.path)
    if not spec or not spec.origin: raise RuntimeError('Cannot locate '+name)
    imports[name]=spec.origin
common=list(Path(imports['sgl_kernel']).parent.glob('common_ops*.so'))
if len(common)!=1: raise RuntimeError('Expected one common_ops DSO')
imports['common_ops']=str(common[0])
loaded=[]
if LOAD_MODULES:
    import torch,sgl_kernel,sglang
    from sgl_kernel import common_ops
    imports=dict(sglang=sglang.__file__,sgl_kernel=sgl_kernel.__file__,common_ops=common_ops.__file__,torch=torch.__file__)
    loaded=sorted({line.split()[-1] for line in open('/proc/self/maps') if '/' in line.split()[-1]})
print(json.dumps(dict(machine=platform.machine(),python=list(sys.version_info[:2]),
soabi=sysconfig.get_config_var('SOABI'),packages=versions,loaded=loaded,
imports=imports)))'''.replace('LOAD_MODULES', repr(load_modules))
    probe_env = dict(env)
    if not load_modules:
        probe_env.pop('LD_PRELOAD', None)
    result = subprocess.run([env['PYTHON'], '-B', *([] if load_modules else ['-S']), '-c', code], env=probe_env,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=360 if os.environ.get('SGLANG_KUNPENG_QWEN4') == '1' else 120)
    if result.returncode:
        raise RuntimeError('运行环境探测失败，进程返回 ' + str(result.returncode) + '：\n'
                           + result.stdout[-2000:] + result.stderr[-6000:])
    info = json.loads(result.stdout.splitlines()[-1])
    expected_python = [3, 11] if python_tag() == '3.11' else [3, 12]
    if info['machine'] != 'aarch64' or info['python'] != expected_python:
        suffix = '（triton-cpu 扩展为 cpython-311 构建）' if expected_python == [3, 11] else ''
        raise RuntimeError(
            f'此部署配方要求 aarch64 / Python {expected_python[0]}.{expected_python[1]}{suffix}')
    expected = Path(env['SGLANG_SOURCE']).resolve() / 'python'
    if expected not in Path(info['imports']['sglang']).resolve().parents:
        raise RuntimeError('实际导入SGLang不是配置的应用')
    kernel_root = env.get('KERNEL_PACKAGE_ROOT')
    if kernel_root and Path(kernel_root).resolve() not in Path(info['imports']['sgl_kernel']).resolve().parents:
        raise RuntimeError('实际导入sgl_kernel不是配置的应用算子包')
    native = {}
    torch_dir = Path(info['imports']['torch']).resolve().parent
    for row in dependencies['roots']:
        path = Path(row['path']).resolve()
        if torch_dir in path.parents:
            native['torch/' + str(path.relative_to(torch_dir))] = sha256(path)
        elif path.name in ('libtilelang_module.so', 'libtvm.so'):
            native[path.name] = sha256(path)
    # Lock non-system numerical/compiler dependencies and what was really loaded.
    prefixes = ('libkupl.so', 'libkutacc.so', 'libomp.so', 'libopenblas.so',
                'libflang', 'libbsmath', 'libtorch', 'libc10.so',
                'libstdc++.so', 'libgcc_s.so', 'libtilelang_module.so', 'libtvm.so')
    selected = {}
    for name, paths in dependencies['resolved'].items():
        if name.startswith(prefixes):
            for path in paths:
                selected.setdefault(name, set()).add(path)
    locations = {}
    for name, paths in sorted(selected.items()):
        hashes = {sha256(path) for path in paths}
        if len(hashes) != 1:
            raise RuntimeError('同名库解析到不同内容：' + name + ': ' + str(sorted(paths)))
        native[name] = hashes.pop()
        locations[name] = sorted(paths)
    for path in info['loaded']:
        if Path(path).name.startswith(prefixes) and sha256(path) not in native.values():
            raise RuntimeError('实际加载库不在已解析依赖中：' + path)
    return {'identity': {key: info[key] for key in ('machine', 'python', 'soabi', 'packages')}
                        | {'native': native},
            'locations': locations, 'imports': info['imports'],
            'common_sha256': sha256(info['imports']['common_ops']),
            'native_import_performed': load_modules}


def differences(expected, actual, prefix=''):
    """Path-independent comparison; exact builds avoid same-SONAME ambiguity."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        rows = []
        for key in sorted(expected.keys() | actual.keys()):
            label = prefix + '/' + key
            if key not in expected or key not in actual:
                rows.append(label + ': 缺失或新增')
            else:
                rows += differences(expected[key], actual[key], label)
        return rows
    return [] if expected == actual else [prefix + ': 构建/版本不一致']


def verify(kit, current, destination):
    lock = json.loads((kit / 'RUNTIME_LOCK.json').read_text())
    errors = differences(lock['identity'], current['identity'])
    if current['common_sha256'] != lock['common_sha256']:
        errors.append('sgl_kernel common_ops 与打包版本不同')
    report = {'ok': not errors, 'mismatches': errors, 'actual': current}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if errors:
        raise RuntimeError('目标环境与构建锁不匹配；见 ' + str(destination) + '\n' + '\n'.join(errors))


def verify_payload(kit):
    manifest = json.loads((kit / 'PAYLOAD_MANIFEST.json').read_text())
    for name, digest in manifest.items():
        path = kit / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise RuntimeError('部署文件变更或缺失：' + name + '；请重新打包，勿混用旧文件')
    actual = {str(p.relative_to(kit / 'app')) for p in (kit / 'app').rglob('*') if p.is_file()
              and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    expected = {name[4:] for name in manifest if name.startswith('app/')}
    if actual != expected:
        raise RuntimeError('app 中存在未登记或缺失的文件，请重新解压部署包')


def validate_images(version):
    images = version / 'numa_images'
    payload = version / 'release'
    package = json.loads((images.parent/'PACKAGE.json').read_text())
    if package['phase'] != 'COMPLETE':
        raise RuntimeError('pack未完成，不启动未准备完整的副本')
    info = json.loads((images/'images.json').read_text())
    # hostname documents where files were prepared; it is not software identity.
    if info['runtime_lock_sha256'] != sha256(payload/'RUNTIME_LOCK.json'):
        raise RuntimeError('NUMA副本与发布版本不同，请使用匹配版本')
    if Path(info['python_prefix']).resolve() != Path(os.environ['PYTHON']).resolve().parent.parent:
        raise RuntimeError('NUMA副本引用的Python环境路径已变化，需重新准备副本')
    expected = {'ranks': 16, 'cpus_per_ddr_numa': 38,
                'ddr_nodes': list(range(16)), 'hbm_nodes': list(range(16, 32))}
    if info.get('topology', expected) != expected:
        raise RuntimeError('NUMA副本拓扑配方不匹配')
    if len(info['images']) != 16 or any(
        not Path(name).is_dir() or Path(name).resolve() != (images / f'rank{i}').resolve()
        for i, name in enumerate(info['images'])
    ):
        raise RuntimeError('NUMA副本目录已移动或不完整，不能引用其他部署的绝对路径')



def copy_config(target, env):
    # Keep the three source files together, including for externally maintained configs.
    if env.get("QWEN_MODEL_CONFIG"):
        folder = Path(env["QWEN_CONFIG_ROOT"])
        entry = Path(env["QWEN_MODEL_CONFIG"])
        if entry.name != str(entry) or not entry.name.endswith((".single.sh", ".pd.sh")):
            raise ValueError("模型配置文件名须以 .single.sh 或 .pd.sh 结尾")
        mode = entry.name.split(".")[-2]  # Rendered PD workers run in single-node mode.
        (target / "config/model").mkdir(parents=True)
        for name in ("config.paths.sh", f"config.{mode}.common.sh", "model/" + entry.name):
            shutil.copy2(folder / name, target / "config" / name)
        if env.get("CLUSTER_STATE_FILE"):
            shutil.copy2(env["DEPLOY_CONFIG"], target / "node_overrides.sh")
        (target / "config.sh").write_text('source "$DEPLOY_TOOLS"/' + shlex.quote("config/model/" + entry.name) + "\n")
    else:
        path = Path(env["DEPLOY_CONFIG"])
        shutil.copy2(path, target / "config.sh")
        for name in ("config.paths.sh", "config.single.sh", "config.pd.sh"):
            if path.with_name(name).is_file():
                shutil.copy2(path.with_name(name), target / name)


def check_paths(env):
    paths = {"PYTHON": "", "MODEL_PATH": "config.json", "KUTACC_PREFIX": "lib/libkutacc.so",
             "KUPL_PREFIX": "lib/libkupl.so", "COMPILER_RUNTIME_LIB": "libomp.so"}
    if not env.get("DEPLOY_RELEASE"):
        paths.update(SGLANG_SOURCE="sgl-kernel/csrc/cpu/CMakeLists.txt", CC="", CXX="")
    if env.get("SGLANG_ENABLE_NOROOT_USER") == "1":
        paths["PERF_TUNE"] = "root_proxy"
    if env.get("SGLANG_KUNPENG_GDN_VERIFY_TILELANG") == "1":
        paths["TL_ROOT"] = "build/libtilelang_module.so"
    missing = [f"{key}  {Path(env.get(key, '')) / suffix}" for key, suffix in paths.items()
               if not env.get(key) or not (Path(env[key]) / suffix).exists()]
    if not env.get("DEPLOY_RELEASE") and not shutil.which(env.get("CMAKE_BIN", "cmake")):
        missing.append("PATH  cmake")
    if env.get("SGLANG_KUNPENG_QWEN4") == "1":
        if not (Path(env["MODEL_PATH"]) / "quant_model_description.json").is_file():
            missing.append("MODEL_PATH  quant_model_description.json")
    if missing:
        raise SystemExit("请核对 config/config.paths.sh 和已安装依赖\\n" + "\\n".join(missing))
    check_qwen4_sdk(env)
    mtp_settings(env)


if __name__ == "__main__":
    check_paths(os.environ)
