"""Select immutable releases independently of per-host service ownership."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid

from instances import write_json
from runtime_contract import sha256, validate_images, verify_payload


def selected(root, release_id=""):
    if not release_id:
        try:
            release_id = json.loads((root / "current.json").read_text())["release_id"]
        except FileNotFoundError:
            return None
    if not isinstance(release_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", release_id):
        raise ValueError("RELEASE_ID 只接受 releases 下的版本名")
    version = root / "releases" / release_id
    if version.is_symlink() or not (version / "PACKAGE.json").is_file():
        raise ValueError(f"版本不存在或未完成打包 {version}")
    package = json.loads((version / "PACKAGE.json").read_text())
    if package["phase"] != "COMPLETE" or not package.get("code_sha256"):
        raise ValueError(f"版本未完成打包 {version}")
    return version


def code_digest(kit, source, receipt):
    """Hash delivered inputs including uncommitted and deleted files, not local settings."""
    files = {name: sha256(kit / name) for name in ("run.sh", "start.py", "VERSION.json")}
    for base, name in ((kit, "tools"), (source, "python/sglang"), (source, "sgl-kernel/python/sgl_kernel")):
        for path in sorted((base / name).rglob("*")):
            if not path.is_file() or any(p in ("__pycache__", ".git") for p in path.parts):
                continue
            if path.name == ".DS_Store" or path.suffix in (".pyc", ".pyo", ".md"):
                continue
            if name.startswith("sgl-kernel/") and (path.suffix == ".so" or ".so." in path.name):
                continue
            files[str(path.relative_to(base))] = sha256(path)
    fields = ("native_source_files", "native_sha256", "build_signature")
    inputs = [files, {k: receipt.get(k) for k in fields}]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


@contextmanager
def publish_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publish.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"已有发布任务正在写入 {root}") from None
        yield


def publish(root, kit, parent, build):
    """Publish only after all images are complete. Image paths must never be renamed."""
    receipt_path = Path(os.environ["KERNEL_BUILD_RECEIPT"])
    if not receipt_path.is_file():
        raise RuntimeError("未找到编译记录，请先执行 build 或直接运行 update")
    receipt = json.loads(receipt_path.read_text())
    source = Path(os.environ["SGLANG_SOURCE"])
    digest = code_digest(kit, source, receipt)
    if parent and parent == selected(root):
        package = json.loads((parent / "PACKAGE.json").read_text())
        if package.get("code_sha256") == digest:
            verify_payload(parent / "release")
            validate_images(parent)
            print(f"发布内容未变化，复用 {parent}")
            return parent
    release_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    version = root / "releases" / release_id
    version.mkdir(parents=True)
    build(kit, version, parent)
    package = json.loads((version / "PACKAGE.json").read_text())
    if package["phase"] != "COMPLETE" or code_digest(kit, source, receipt) != digest:
        raise RuntimeError("发布未完成或打包期间源码已变化，当前版本保持不变")
    validate_images(version)
    write_json(version / "PACKAGE.json", dict(package, code_sha256=digest))
    write_json(root / "current.json", {"release_id": release_id})
    print(f"发布完成 {version}")
    return version


if __name__ == "__main__":
    root = Path(os.environ["DEPLOY_DIR"]).resolve()
    version = selected(root, os.environ.get("RELEASE_ID"))
    print(version or "")
