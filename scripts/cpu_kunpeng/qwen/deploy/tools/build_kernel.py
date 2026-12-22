"""CMake-owned incremental CPU build; immutable deployments consume its output."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from instances import write_json
from runtime_contract import (
    check_qwen4_sdk, kernel_source_files, native_source_files, python_tag, sha256, verify_kernel_source,
)


def build_signature(env):
    probe = ('import json,sysconfig,torch; print(json.dumps(dict('
             'soabi=sysconfig.get_config_var("SOABI"),torch=torch.__version__,'
             'cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI)))')
    return {
        'source': str(Path(env['SGLANG_SOURCE']).resolve()),
        'python': str(Path(env['PYTHON']).resolve()),
        'python_abi': json.loads(subprocess.check_output([env['PYTHON'], '-c', probe], env=env, text=True).splitlines()[-1]),
        'compilers': {k: {'path': str(Path(env[k]).resolve()),
                          'version': subprocess.check_output([env[k], '--version'], env=env, text=True).splitlines()[0]}
                      for k in ('CC', 'CXX')},
        'sdk': {k: {'prefix': str(Path(env[k]).resolve()),
                    'library': sha256(Path(env[k]) / 'lib' / library),
                    'headers': {str(p.relative_to(Path(env[k]) / 'include')): sha256(p)
                                for p in sorted((Path(env[k]) / 'include').rglob('*')) if p.is_file()}}
                for k, library in [('KUTACC_PREFIX', 'libkutacc.so'), ('KUPL_PREFIX', 'libkupl.so')]},
        'flags': {k: env.get(k, '') for k in ('CFLAGS', 'CXXFLAGS', 'LDFLAGS')},
        'build_type': 'Release',
    }


def build_environment():
    for key in ('PYTHON', 'CC', 'CXX'):
        if not Path(os.environ[key]).is_file():
            raise FileNotFoundError(key + ': ' + os.environ[key])
    env = dict(os.environ)
    check_qwen4_sdk(env)
    for key in ('LD_PRELOAD', 'PYTHONHOME', 'PYTHONPATH'):
        env.pop(key, None)
    python = Path(env['PYTHON'])
    vendor = python.parent.parent
    env.update(CONDA_PREFIX=str(vendor),
               KUTACC_LIB=env['KUTACC_PREFIX'] + '/lib', KUTACC_INCLUDE=env['KUTACC_PREFIX'] + '/include',
               CPATH=env['KUPL_PREFIX'] + '/include', LIBRARY_PATH=env['KUPL_PREFIX'] + '/lib')
    env['PATH'] = ':'.join((str(python.parent), str(Path(env['CXX']).parent), env['PATH']))
    libraries = [env['KUTACC_LIB'], env['KUPL_PREFIX'] + '/lib', str(vendor / 'lib'),
                 str(vendor / f'lib/python{python_tag()}/site-packages/torch/lib'),
                 env.get('COMPILER_RUNTIME_LIB', ''), env.get('EXTRA_LIBRARY_PATH', '')]
    env['LD_LIBRARY_PATH'] = ':'.join(p for p in libraries if p)
    return env


def main(full=False):
    source = Path(os.environ['SGLANG_SOURCE']).resolve()
    deploy = Path(os.environ['DEPLOY_DIR']).resolve()
    cache = Path(os.environ.get('BUILD_CACHE_DIR') or deploy / 'build').resolve()
    build, kernel = cache / 'sgl-kernel', cache / 'kernel'
    env = build_environment()
    python = Path(env['PYTHON'])
    libraries = env['LD_LIBRARY_PATH'].split(':')
    cache.mkdir(parents=True, exist_ok=True)
    deploy.mkdir(parents=True, exist_ok=True)
    with (cache / '.build.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = cache / 'BUILD_STATE.json'
        previous = json.loads(state_path.read_text()) if state_path.is_file() else None
        signature = build_signature(env)
        if previous and previous.get('build_signature') != signature:
            raise RuntimeError('源码路径、SDK、编译器、ABI或编译选项已变化；请选择新的BUILD_CACHE_DIR，不能混用旧对象')
        if build.exists() and not previous:
            raise RuntimeError('这是未登记的旧CMake目录；请选择新的BUILD_CACHE_DIR建立缓存，不手工拼接旧对象')
        native_inputs = native_source_files(source)
        inputs = kernel_source_files(source)
        changed = sorted(n for n in native_inputs.keys() | (previous or {}).get('native_source_files', {}).keys()
                         if native_inputs.get(n) != (previous or {}).get('native_source_files', {}).get(n))
        record = {'phase': 'BUILDING', 'started_epoch': time.time(), 'source': str(source),
                  'build': str(build), 'cache': str(cache), 'kernel_root': str(kernel),
                  'fresh_build': previous is None, 'incremental_build': previous is not None,
                  'prebuilt_kernel_input': False, 'commands': [], 'libraries': libraries,
                  'build_signature': signature, 'native_source_files': native_inputs,
                  'source_files': inputs, 'changed_native_inputs': changed,
                  'dependencies': {k: {'prefix': env[k], 'sha256': signature['sdk'][k]['library']}
                                   for k in ('KUTACC_PREFIX', 'KUPL_PREFIX')}}
        logs = deploy / 'logs/build' / str(time.time_ns())
        logs.mkdir(parents=True)
        record['logs'] = str(logs)
        report = deploy / 'KERNEL_BUILD.json'
        def save():
            write_json(state_path, record)
            write_json(report, record)
        def call(argv, name):
            record['commands'].append([str(x) for x in argv]); save()
            with (logs / name).open('w') as stream:
                subprocess.run(list(map(str, argv)), env=env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
        try:
            try:
                record['source_commit'] = subprocess.check_output(
                    ['git', '-C', str(source), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
            except (subprocess.CalledProcessError, FileNotFoundError):
                record['source_commit'] = None
            reusable = (previous and previous.get('phase') == 'COMPLETE' and not changed and not full
                        and previous.get('native_sha256')
                        and all((kernel/'sgl_kernel'/n).is_file() for n in previous['native_sha256']))
            if reusable:
                record.update(native_build_invoked=False, native_sha256=previous['native_sha256'],
                              compiled_translation_units=0)
            else:
                # Hashes detect restored older timestamps too. Touch only changed
                # existing inputs so CMake's normal dependency graph invalidates users.
                for name in changed:
                    if (source/name).is_file():
                        os.utime(source/name, None)
                call([env.get('CMAKE_BIN', 'cmake'), '-S', source/'sgl-kernel/csrc/cpu', '-B', build,
                      '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
                      '-DCMAKE_C_COMPILER='+env['CC'], '-DCMAKE_CXX_COMPILER='+env['CXX'],
                      '-DPython_EXECUTABLE='+str(python), '-DCMAKE_INSTALL_PREFIX='+str(kernel),
                      '-DCMAKE_INSTALL_RPATH='+';'.join(p for p in libraries if p)], 'configure.log')
                command = [env.get('CMAKE_BIN', 'cmake'), '--build', build, '--parallel', env.get('BUILD_JOBS', '16')]
                if full: command.append('--clean-first')
                call(command, 'build.log')
                call([env.get('CMAKE_BIN', 'cmake'), '--install', build], 'install.log')
                native = list((kernel/'sgl_kernel').glob('*.so'))
                if not any(p.name.startswith('common_ops') for p in native):
                    raise RuntimeError('CMake did not install common_ops')
                record.update(native_build_invoked=True, native_sha256={p.name: sha256(p) for p in native},
                              compiled_translation_units=None,
                              compile_database_entries=len(json.loads((build/'compile_commands.json').read_text())))
                # CMake/Make/Ninja logs are authoritative for actual translation units;
                # compile_commands contains every target, not a recompilation count.
            shutil.copytree(source/'sgl-kernel/python/sgl_kernel', kernel/'sgl_kernel', dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('*.so', '*.so.*', '*.pyc', '__pycache__'))
            verify_kernel_source(source, record)
            record.update(phase='COMPLETE', finished_epoch=time.time())
        except BaseException as error:
            record.update(phase='FAILED', error=repr(error)); raise
        finally:
            save()
    print(json.dumps({k:record[k] for k in ('phase','cache','native_build_invoked','changed_native_inputs','logs')}, indent=2))
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='CMake clean-first within the same toolchain cache')
    args = parser.parse_args()
    main(full=args.full)
