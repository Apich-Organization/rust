"""Verify and run the toolchain extracted from a native release archive."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def check(archive, root):
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if Path(f"{archive}.sha256").read_text().strip() != f"{digest}  {archive.name}":
        raise RuntimeError(f"invalid checksum for {archive}")
    if archive.suffix == ".zip":
        shutil.unpack_archive(archive, root)
    else:
        shutil.unpack_archive(archive, root, filter="data")
    (toolchain,) = root.iterdir()
    binaries = toolchain / "bin"
    exe = ".exe" if os.name == "nt" else ""
    cargo = binaries / f"cargo{exe}"
    rustc = binaries / f"rustc{exe}"
    project = root / "probe"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname="release_probe"\nversion="0.1.0"\nedition="2024"\n'
    )
    (project / "src/main.rs").write_text('fn main(){println!("release probe passed");}')
    env = dict(os.environ, RUSTC=str(rustc),
               CARGO_NET_OFFLINE="true", CARGO_TARGET_DIR=str(root / "target"),
               PATH=str(binaries) + os.pathsep + os.environ["PATH"])
    for key in ("RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_JIT_DAG", "CARGO_JIT_DAEMON"):
        env.pop(key, None)
    host = subprocess.check_output([rustc, "-vV"], text=True, env=env)
    triple = next(line[6:] for line in host.splitlines() if line.startswith("host: "))
    if not toolchain.name.endswith("-" + triple):
        raise RuntimeError(f"wrong host compiler {triple} in {archive.name}")

    def run(*args, check=True):
        return subprocess.run([cargo, "jit", *args], cwd=project, env=env, text=True,
                              stdout=subprocess.PIPE, timeout=180, check=check)

    try:
        run("check", "--offline")
        run("build", "--offline")
        binary = root / "target" / "debug" / f"release_probe{exe}"
        if subprocess.check_output([binary], cwd=project, env=env, timeout=30).strip() != b"release probe passed":
            raise RuntimeError("unexpected native execution output")
        for _ in range(2):
            if "release probe passed" not in run("run").stdout:
                raise RuntimeError("unexpected JIT execution output")
    finally:
        run("daemon", "stop", check=False)
    print(f"Verified {archive.name} on {triple}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.archive.resolve(), Path(tmp))
