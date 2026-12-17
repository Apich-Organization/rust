"""Exercise a slow, failing cold producer and reuse the same driver."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

import probe_compiler


def check(root, cargo, daemon):
    rustc = probe_compiler.install(root, "cold link")
    trace = root / "trace"
    trace.touch()
    app = root / "app"
    cold = root / "cold"
    for package in (cold, app):
        (package / "src").mkdir(parents=True)
        deps = '\n[dependencies]\ncold = {path="../cold"}\n' if package == app else ""
        (package / "Cargo.toml").write_text(
            f'[package]\nname="{package.name}"\nversion="0.1.0"\nedition="2024"\n{deps}'
        )
    (cold / "src/lib.rs").write_text('#[inline(never)] pub fn value() -> u32 { 42 }')
    (app / "src/main.rs").write_text(
        'fn main() { std::fs::write("executed", cold::value().to_string()).unwrap(); }'
    )
    local_daemon = daemon
    if sys.platform == "linux":
        local_daemon = root / "jit-daemon"
        shutil.copy2(daemon, local_daemon)
    env = dict(os.environ, RUSTC=str(rustc), CARGO_JIT_DAEMON=str(local_daemon),
               CARGO_JIT_TRACE=str(trace), CARGO_TARGET_DIR=str(root / "target"),
               CARGO_JIT_WORKERS="1", CARGO_JIT_WATCH="0")

    def run(*args):
        return subprocess.run([cargo, "jit", *args], cwd=app, env=env, capture_output=True,
                              text=True, timeout=100)

    try:
        # A rebuild can unlink the running coordinator's binary before
        # another worker is needed. It must spawn its own matching image.
        started = run("daemon", "start")
        assert started.returncode == 0, started.stderr
        if sys.platform == "linux":
            local_daemon.unlink()
        failure = run("run")
        assert failure.returncode and "intentional cold link failure" in failure.stderr, failure.stderr
        assert not (app / "executed").exists()
        assert "cold_link_async" in trace.read_text()
        for _ in range(2):
            success = run("run")
            assert success.returncode == 0, success.stderr
            assert (app / "executed").read_text() == "42"
            (app / "executed").unlink()
        assert trace.read_text().count("cold_link_async") == 2
        print("overlap, failure before execution, link retry and warm reuse passed")
    finally:
        run("daemon", "stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), args.cargo.resolve(), args.daemon.resolve())
