#!/usr/bin/env python3
"""Package a native cargo-jit toolchain and checksum without publishing staging files."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def write_install_scripts(staging: Path, is_windows: bool) -> None:
    if is_windows:
        (staging / "install.ps1").write_text(
            '$ErrorActionPreference = "Stop"\n'
            '$root = Split-Path -Parent $MyInvocation.MyCommand.Path\n'
            'rustup toolchain link cargo-jit "$root"\n'
            'if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n'
            'Write-Host "Linked cargo-jit toolchain. Run: rustup run cargo-jit cargo jit --help"\n',
            encoding="utf-8",
        )
    else:
        script = staging / "install.sh"
        script.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'rustup toolchain link cargo-jit "$ROOT"\n'
            'echo "Linked cargo-jit toolchain. Run: rustup run cargo-jit cargo jit --help"\n',
            encoding="utf-8",
        )
        os.chmod(script, 0o755)


def create_archive(staging: Path, out_dir: Path, is_windows: bool) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_windows:
        archive_path = out_dir / f"{staging.name}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(staging.rglob("*")):
                zf.write(p, p.relative_to(staging.parent))
        return archive_path
    archive_path = out_dir / f"{staging.name}.tar.gz"
    with tarfile.open(archive_path, "w:gz", compresslevel=5) as tf:
        tf.add(staging, arcname=staging.name)
    return archive_path


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Package cargo-jit release archive")
    parser.add_argument("--version", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--sysroot-dir", required=True, type=Path)
    parser.add_argument("--jit-target-dir", required=True, type=Path)
    parser.add_argument("--cargo-bin", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    for label in (args.version, args.target):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]{0,100}", label):
            parser.error(f"invalid release label {label!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"cargo-jit-{args.version}-{args.target}"
    with tempfile.TemporaryDirectory(dir=args.out_dir) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        windows = "windows" in args.target
        populate(args, staging, windows)
        archive = create_archive(staging, Path(tmp), windows)
        digest = sha256_file(archive)
        checksum = Path(tmp) / f"{archive.name}.sha256"
        checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
        for path in (archive, checksum):
            path.replace(args.out_dir / path.name)
    print(f"Packaged {archive.name} (sha256: {digest})")


def linked_directories(directory: str, names: list[str]) -> set[str]:
    paths = (Path(directory) / name for name in names)
    return {p.name for p in paths if p.is_dir() and (p.is_symlink() or p.is_junction())}


def populate(args: argparse.Namespace, staging: Path, is_windows: bool) -> None:
    exe = ".exe" if is_windows else ""
    dylib_ext = "dll" if is_windows else ("dylib" if "apple" in args.target else "so")
    for license_name in ("LICENSE-APACHE", "LICENSE-MIT"):
        shutil.copy2(Path(__file__).resolve().parents[2] / license_name, staging / license_name)

    # Copy binaries (and Windows runtime DLLs in sysroot/bin such as rustc_driver-*.dll)
    for bin_name in [f"rustc{exe}", f"rustdoc{exe}"]:
        src = args.sysroot_dir / "bin" / bin_name
        if not copy_if_exists(src, staging / "bin" / bin_name) and bin_name.startswith("rustc"):
            raise RuntimeError(f"missing required compiler binary: {src}")
    if is_windows and (args.sysroot_dir / "bin").exists():
        for dll in (args.sysroot_dir / "bin").glob("*.dll"):
            copy_if_exists(dll, staging / "bin" / dll.name)
    if not copy_if_exists(args.cargo_bin, staging / "bin" / f"cargo{exe}"):
        raise RuntimeError(f"missing required cargo binary: {args.cargo_bin}")
    daemon_src = args.jit_target_dir / "release" / f"jit-daemon{exe}"
    if not copy_if_exists(daemon_src, staging / "bin" / f"jit-daemon{exe}"):
        raise RuntimeError(f"missing required jit-daemon binary: {daemon_src}")

    lib = staging / "lib"
    # Bootstrap links rustlib/src and rustlib/rustc-src back to the checkout.
    # Only traverse the native runtime directories, never the whole sysroot.
    source = args.sysroot_dir / "lib"
    for path in source.iterdir():
        if path.is_file() and (path.name.endswith(f".{dylib_ext}") or ".so." in path.name):
            copy_if_exists(path, lib / path.name)
    runtime = source / "rustlib" / args.target
    target = lib / "rustlib" / args.target
    for component in ("bin", "lib", "codegen-backends"):
        directory = runtime / component
        if directory.is_dir():
            if directory.is_symlink() or directory.is_junction():
                raise RuntimeError(f"unexpected linked runtime directory: {directory}")
            shutil.copytree(directory, target / component, ignore=linked_directories)
    driver_dir = staging / "bin" if is_windows else lib
    for directory, pattern in (
        (target / "lib", "libstd*.rlib"),
        (target / "lib", "libproc_macro*.rlib"),
        (driver_dir, f"*rustc_driver*.{dylib_ext}"),
        (target / "codegen-backends", f"*rustc_codegen_cranelift*.{dylib_ext}"),
    ):
        if not any(path.is_file() and path.stat().st_size for path in directory.glob(pattern)):
            raise RuntimeError(f"incomplete sysroot, missing {directory / pattern}")
    write_install_scripts(staging, is_windows)


if __name__ == "__main__":
    main()
