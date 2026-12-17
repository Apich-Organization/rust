"""Hold an archive producer until the primary completes analysis."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import probe_compiler


def check(root, cargo, daemon):
    rustc = probe_compiler.install(root, "late archive")
    trace = root / "trace"
    trace.touch()
    (root / "src").mkdir()
    (root / "dep/src").mkdir(parents=True)
    (root / "Cargo.toml").write_text(
        '[package]\nname="app"\nversion="0.1.0"\nedition="2024"\n'
        '[workspace]\nmembers=["dep"]\n[dependencies]\ndep={path="dep"}\n'
    )
    (root / "dep/Cargo.toml").write_text(
        '[package]\nname="dep"\nversion="0.1.0"\nedition="2024"\n'
    )
    (root / "dep/src/lib.rs").write_text('pub fn f() -> u32 { 42 }')
    (root / "src/main.rs").write_text(
        'fn main(){std::fs::write("executed",dep::f().to_string()).unwrap();}'
    )
    env = dict(os.environ, RUSTC=str(rustc), CARGO_JIT_WORKERS="1", CARGO_JIT_DAG="1",
               CARGO_JIT_DAG_WORKERS="0",
               CARGO_JIT_TRACE=str(trace), CARGO_JIT_DAEMON=str(daemon),
               CARGO_TARGET_DIR=str(root / "target"))

    def run(*args):
        return subprocess.run([cargo, "jit", *args], cwd=root, env=env,
                              capture_output=True, text=True, timeout=90)

    try:
        failure = run("run")
        assert failure.returncode and "intentional late archive failure" in failure.stderr, failure.stderr
        assert not (root / "executed").exists()
        for _ in range(2):
            success = run("run")
            assert success.returncode == 0, success.stderr
            assert (root / "executed").read_text() == "42"
            (root / "executed").unlink()
        assert trace.read_text().count("dag_start crate=dep") == 2
        print("primary analysis overlap, late producer failure and retry passed")
    finally:
        run("daemon", "stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), args.cargo.resolve(), args.daemon.resolve())
