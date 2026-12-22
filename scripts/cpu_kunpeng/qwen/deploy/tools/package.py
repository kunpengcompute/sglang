"""Freeze this application and prepare reusable rank images; retain no archive."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import releases

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_dependencies import check as check_dependencies
from tools.runtime_contract import environment, sha256, snapshot, verify_payload, verify_kernel_source, copy_config


def copy_or_link(src, dst, old, counts):
    if old and old.is_file() and sha256(src) == sha256(old):
        os.link(old, dst)
        action = "linked"
    else:
        shutil.copy2(src, dst)
        action = "copied"
    if counts is not None:
        counts[action] += 1
    return dst


def copy_tree(source, target, reuse=None, counts=None, ignore_native=False):
    source = Path(source)

    def copy_file(src, dst):
        old = Path(reuse) / Path(src).relative_to(source) if reuse else None
        return copy_or_link(src, dst, old, counts)

    patterns = ['__pycache__', '*.pyc', '.DS_Store', '.git']
    if ignore_native: patterns += ['*.so', '*.so.*']
    shutil.copytree(source, target, symlinks=False, copy_function=copy_file,
                    ignore=shutil.ignore_patterns(*patterns))



def stage_gems_artifacts(source, stage, parent, counts):
    """Package only the replay DSOs referenced by the source manifest.

    The development artifacts directory also holds large build caches; copying
    it wholesale would bloat every release.  Rewrite each ARTIFACT so= entry
    to a basename relative to the manifest; gem_plan.cpp resolves it against
    the manifest directory at load time.
    """
    manifest = (Path(source) / 'sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts'
                / 'gems_replay.manifest')
    if not manifest.is_file():
        print('FlagGems replay manifest not found; skip packaging artifacts', flush=True)
        return None
    target = Path(stage) / 'gems_replay/artifacts'
    target.mkdir(parents=True, exist_ok=True)
    lines = manifest.read_text().splitlines()
    by_name = {}
    rewritten = []
    for line in lines:
        if not line.startswith('ARTIFACT '):
            rewritten.append(line)
            continue
        parts = line.split()
        found = False
        for i, token in enumerate(parts):
            if not token.startswith('so='):
                continue
            raw = token[3:]
            src = Path(raw)
            if not src.is_absolute():
                src = manifest.parent / src
            src = src.resolve()
            if not src.is_file():
                raise FileNotFoundError('FlagGems artifact missing: ' + str(src))
            if src.name in by_name and by_name[src.name] != src:
                raise RuntimeError('duplicate FlagGems artifact basename: ' + src.name)
            by_name[src.name] = src
            parts[i] = 'so=' + src.name
            found = True
        if not found:
            raise RuntimeError('FlagGems ARTIFACT without so=: ' + line)
        rewritten.append(' '.join(parts))
    for name, src in sorted(by_name.items()):
        old = (Path(parent) / 'release/gems_replay/artifacts' / name) if parent else None
        if parent and not old.exists():
            legacy = parent / 'release/app/sglang/sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts' / name
            if legacy.exists():
                old = legacy
        copy_or_link(src, target / name, old, counts)
    (target / 'gems_replay.manifest').write_text('\n'.join(rewritten) + '\n')
    print(f'FlagGems replay artifacts: {len(by_name)} DSOs -> {target}', flush=True)
    return target


def build(kit, deploy, reuse_from=None):
    if (kit / 'RUNTIME_LOCK.json').exists():
        raise RuntimeError('这是已冻结的部署包；更新代码请从构建工具重新打包')
    deploy.mkdir(parents=True, exist_ok=True)
    if (deploy / 'release').exists() or (deploy / 'numa_images').exists():
        raise FileExistsError('使用新的DEPLOY_DIR，不覆盖release或NUMA副本')
    parent = Path(reuse_from).resolve() if reuse_from else None
    if parent:
        if json.loads((parent/'PACKAGE.json').read_text())['phase'] != 'COMPLETE':
            raise RuntimeError('父部署未完成pack，不能增量复用')
        verify_payload(parent/'release')
    counts = {'linked': 0, 'copied': 0}
    env = environment(dependencies_only=True)
    receipt = Path(env.get('KERNEL_BUILD_RECEIPT') or deploy / 'KERNEL_BUILD.json')
    kernel_build = json.loads(receipt.read_text())
    if kernel_build['phase'] != 'COMPLETE':
        raise RuntimeError('构建记录未完成，请先在部署目录执行 bash run.sh build "$CFG"')
    allowed_kernel_roots = {Path(kernel_build['kernel_root']).resolve()}
    if parent:
        allowed_kernel_roots.add(parent/'release/app/kernel')
    if Path(env['KERNEL_PACKAGE_ROOT']).resolve() not in allowed_kernel_roots:
        raise RuntimeError('算子输入不是本次源码构建输出')
    verify_kernel_source(env['SGLANG_SOURCE'], kernel_build)
    for key, library in [('KUTACC_PREFIX', 'libkutacc.so'), ('KUPL_PREFIX', 'libkupl.so')]:
        if sha256(Path(env[key])/'lib'/library) != kernel_build['dependencies'][key]['sha256']:
            raise RuntimeError('SDK与原构建记录不匹配：' + key)
    report = check_dependencies(env, deploy / 'PACKAGE_DEPENDENCIES.json')
    current = snapshot(env, report, load_modules=False)
    if parent and json.loads((parent/'release/RUNTIME_LOCK.json').read_text())['identity'] != current['identity']:
        raise RuntimeError('Python、Torch或运行库版本变化；请去掉--from执行完整pack')
    source = Path(env['SGLANG_SOURCE']).resolve()
    kernel = Path(current['imports']['sgl_kernel']).resolve().parent
    try:
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty = None, 'source has no Git metadata; payload hashes are authoritative'
    with tempfile.TemporaryDirectory(prefix='.qwen-pack-', dir=deploy) as tmp:
        stage = Path(tmp) / 'qwen_920f_deploy'
        stage.mkdir()
        for name in ('run.sh', 'start.py', 'README.md', 'ADVANCED.md', 'VERSION.json'):
            shutil.copy2(kit / name, stage / name)
        copy_config(stage, env)
        copy_tree(kit / 'tools', stage / 'tools', parent/'release/tools' if parent else None, counts)
        shutil.copy2(receipt, stage / 'KERNEL_BUILD.json')
        (stage / 'app/sglang/python').mkdir(parents=True)
        copy_tree(source / 'python/sglang', stage / 'app/sglang/python/sglang',
                  parent/'release/app/sglang/python/sglang' if parent else None, counts)
        for name in ('LICENSE', 'NOTICE'):
            if (source / name).is_file():
                shutil.copy2(source / name, stage / 'app/sglang' / name)
        # Wrappers always come from today's source, even when C++ is unchanged.
        copy_tree(source/'sgl-kernel/python/sgl_kernel', stage/'app/kernel/sgl_kernel',
                  parent/'release/app/kernel/sgl_kernel' if parent else None, counts, ignore_native=True)
        for native_file in kernel.glob('*.so'):
            target = stage/'app/kernel/sgl_kernel'/native_file.name
            if target.exists(): target.unlink()
            old = parent/'release/app/kernel/sgl_kernel'/native_file.name if parent else None
            copy_or_link(native_file, target, old, counts)
        gems_artifacts = stage_gems_artifacts(source, stage, parent, counts)
        # Do not accidentally distribute installed vendor runtimes inside a kernel package.
        banned = ('libkupl', 'libkutacc', 'libomp', 'libtorch', 'libc10', 'libopenblas',
                  'libflang', 'libbsmath', 'libstdc++', 'libgcc_s')
        for path in (stage / 'app').rglob('*'):
            if path.is_file() and path.name.startswith(banned) and '.so' in path.name:
                raise RuntimeError('应用目录含外部运行库，请清理安装包再构建：' + str(path))
        copied_common = stage / 'app/kernel/sgl_kernel' / Path(current['imports']['common_ops']).name
        if kernel_build['native_sha256'].get(copied_common.name) != current['common_sha256']:
            raise RuntimeError('common_ops不是本轮编译生成的文件')
        if sha256(copied_common) != current['common_sha256']:
            raise RuntimeError('构建中算子库发生变化，请停止更新后重试')
        actual_native = {p.name: sha256(p) for p in (stage/'app/kernel/sgl_kernel').glob('*.so')}
        if actual_native != kernel_build['native_sha256']:
            raise RuntimeError('原生库集合或哈希与构建记录不同')
        lock = {'schema': 1, 'policy': 'exact-vendor-builds-external-paths-may-change',
                'identity': current['identity'], 'common_sha256': current['common_sha256']}
        (stage / 'RUNTIME_LOCK.json').write_text(json.dumps(lock, indent=2) + '\n')
        provenance = {'source_commit': commit, 'source_dirty_status': dirty,
                      'build_imports': current['imports'], 'build_library_paths': current['locations'],
                      'external_libraries_in_release': False, 'model_weights_in_release': False,
                      'numa_copies_created_on_target': 16, 'new_model_service_validation': False,
                      'kernel_source_build': kernel_build}
        (stage / 'BUILD_INFO.json').write_text(json.dumps(provenance, indent=2) + '\n')
        version = json.loads((stage / 'VERSION.json').read_text())
        version.update(source_commit=commit, reference_common_ops_sha256=current['common_sha256'],
                       launcher_revision=version['launcher_revision'],
                       current_validation='packaging_and_runtime_contract_only_no_new_model_test')
        (stage / 'VERSION.json').write_text(json.dumps(version, indent=2) + '\n')
        # The external config remains editable and outside payload integrity checks.
        config = (stage / 'config.sh').read_text()
        config = config.replace('export SGLANG_SOURCE="/请填写/sglang"',
                                'export SGLANG_SOURCE="${DEPLOY_TOOLS}/app/sglang"')
        config = config.replace('export KERNEL_PACKAGE_ROOT=""',
                                'export KERNEL_PACKAGE_ROOT="${DEPLOY_TOOLS}/app/kernel"')
        if gems_artifacts is not None:
            manifest_ref = '${DEPLOY_TOOLS}/gems_replay/artifacts/gems_replay.manifest'
            line = 'export SGLANG_FLAGGEMS_REPLAY_MANIFEST="' + manifest_ref + '"'
            pattern = r'(?m)^\s*export\s+SGLANG_FLAGGEMS_REPLAY_MANIFEST=.*$'
            if re.search(pattern, config):
                config = re.sub(pattern, line, config)
            else:
                if not config.endswith('\n'):
                    config += '\n'
                config += '# packaged FlagGems replay manifest\n' + line + '\n'
        (stage / 'config.sh').write_text(config)
        manifest = {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob('*'))
                    if p.is_file() and p != stage / 'config.sh'}
        (stage / 'PAYLOAD_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
        verify_payload(stage)
        release = deploy / 'release'
        stage.rename(release)
    # NUMA images reference the final frozen app, never a temporary staging path.
    image_env = dict(env, DEPLOY_TOOLS=str(release),
                     SGLANG_SOURCE=str(release / 'app/sglang'),
                     KERNEL_PACKAGE_ROOT=str(release / 'app/kernel'))
    image_env['PYTHONPATH'] = str(release / 'app/sglang/python') + ':' + str(release / 'app/kernel')
    logs = deploy / 'logs/pack'
    logs.mkdir(parents=True, exist_ok=True)
    result = {'phase': 'PREPARING_IMAGES', 'release': str(release),
              'source_commit': commit, 'application_files': len(manifest),
              'source_build_receipt': str(receipt), 'native_recompiled': False,
              'incremental_parent': str(parent) if parent else None, 'payload_files': counts}
    receipt_path = deploy / 'PACKAGE.json'
    receipt_path.write_text(json.dumps(result, indent=2) + '\n')
    try:
        with (logs / 'numa_images.log').open('w') as log:
            command = [env['CLIENT_PYTHON'], '-u', '-B', '-S',
                release / 'tools/prepare_numa_images.py', '--python', env['PYTHON'],
                '--kutacc-prefix', env['KUTACC_PREFIX'], '--kupl-prefix', env['KUPL_PREFIX'],
                '--runtime-lock', release / 'RUNTIME_LOCK.json',
                '--output', deploy / 'numa_images']
            if parent: command += ['--reuse-from', parent/'numa_images']
            subprocess.run(command, env=image_env, stdout=log,
                stderr=subprocess.STDOUT, check=True)
        result['phase'] = 'COMPLETE'
    except BaseException as error:
        result.update(phase='FAILED', error=repr(error), log=str(logs / 'numa_images.log'))
        if isinstance(error, subprocess.CalledProcessError):
            raise RuntimeError('NUMA副本准备失败，详细日志：' + str(logs / 'numa_images.log')) from error
        raise
    finally:
        receipt_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from', '--reuse-from', dest='reuse_from', type=Path)
    parser.add_argument('--update', action='store_true', help='Build only if native inputs changed, then publish a new deployment')
    args = parser.parse_args()
    deploy = Path(os.environ['DEPLOY_DIR']).expanduser().resolve()
    if os.environ.get("QWEN_MODEL_CONFIG"):
        if os.environ.get("RELEASE_ID"):
            raise ValueError("已固定历史版本，请直接 start 或先清空 RELEASE_ID 再发布")
        with releases.publish_lock(deploy):
            if args.update and not args.reuse_from:
                args.reuse_from = releases.selected(deploy)
            return publish(args, deploy)
    return publish(args, deploy)


def publish(args, deploy):
    if (deploy/'release').exists():
        raise FileExistsError('代码更新请设置新的DEPLOY_DIR；旧release不覆盖，BUILD_CACHE_DIR可保持不变')
    if args.update:
        reuse_native = False
        if args.reuse_from:
            previous = args.reuse_from.resolve()/'release'
            old_receipt = previous/'KERNEL_BUILD.json'
            record = json.loads(old_receipt.read_text())
            try:
                verify_kernel_source(os.environ['SGLANG_SOURCE'], record)
                reuse_native = all(sha256(Path(os.environ[k])/'lib'/lib) == record['dependencies'][k]['sha256']
                    for k,lib in [('KUTACC_PREFIX','libkutacc.so'),('KUPL_PREFIX','libkupl.so')])
            except RuntimeError:
                pass
            if reuse_native and record.get('build_signature'):
                from build_kernel import build_signature, build_environment
                if build_signature(build_environment()) != record['build_signature']:
                    raise RuntimeError('工具链或 SDK 变化，请换 BUILD_CACHE_DIR 后执行 build 和 pack')
            if reuse_native:
                os.environ['KERNEL_BUILD_RECEIPT'] = str(old_receipt)
                os.environ['KERNEL_PACKAGE_ROOT'] = str(previous/'app/kernel')
                print('Python/工具更新：复用父部署原生库，跳过CMake', flush=True)
        if not reuse_native:
            from build_kernel import main as compile_kernel
            record = compile_kernel()
            os.environ['KERNEL_BUILD_RECEIPT'] = str(deploy/'KERNEL_BUILD.json')
            os.environ['KERNEL_PACKAGE_ROOT'] = record['kernel_root']
    kit = Path(os.environ['DEPLOY_TOOLS'])
    if os.environ.get('QWEN_MODEL_CONFIG'):
        parent = args.reuse_from.resolve() if args.reuse_from else None
        return releases.publish(deploy, kit, parent, build)
    build(kit, deploy, args.reuse_from)
    return deploy


if __name__ == '__main__':
    if '--deploy' in sys.argv:
        # Return the exact published directory to this launch, even if another update follows.
        from contextlib import redirect_stdout
        sys.argv.remove('--deploy')
        with redirect_stdout(sys.stderr):
            version = main()
        print(version)
    else:
        main()
