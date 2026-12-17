"""Native integration checks for Cargo artifacts, worker reuse and incremental restarts."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check(root, cargo, daemon):
    trace = root / "trace"
    trace.touch()
    target = root / "target"
    env = dict(os.environ, CARGO_JIT_DAEMON=str(daemon), CARGO_JIT_TRACE=str(trace),
               CARGO_JIT_NATIVE_WORKERS="1", CARGO_TARGET_DIR=str(target),
               CARGO_JIT_WORKERS="1", CARGO_JIT_WATCH="0", CARGO_JIT_PERSIST="1",
               CARGO_JIT_PERSIST_QUERIES="1", CARGO_JIT_DISK_MB="128")
    (root / "Cargo.toml").write_text(
        '[package]\nname="probe"\nversion="0.1.0"\nedition="2024"\n'
    )
    (root / "src").mkdir()
    src = root / "src/main.rs"

    def edit(n):
        src.write_text('fn stable() -> i32 { 40 }\n'
                       f'fn main() {{ println!("{{}}", stable() + {n}); }}\n')

    def invoke(*args, fail=False):
        offset = trace.stat().st_size
        r = subprocess.run([cargo, *args], env=env, cwd=root, text=True,
                           capture_output=True, timeout=120)
        events = trace.read_bytes()[offset:].decode()
        assert r.returncode == (101 if fail else 0), (args, r.stderr, events)
        return r.stdout, events

    try:
        for mode in ("check", "build"):
            edit(1)
            _, cold = invoke("jit", mode, "--offline")
            pid = re.search(r"native pid=(\d+) reused=false", cold)
            assert pid, cold
            edit(2)
            _, warm = invoke("jit", mode, "--offline")
            assert f"native pid={pid[1]} reused=true" in warm, warm
            _, fresh = invoke("jit", mode, "--offline")
            assert "native pid=" not in fresh
            out, _ = invoke(mode, "--offline", "--message-format=json")
            artifacts = [m for m in map(json.loads, out.splitlines())
                         if m["reason"] == "compiler-artifact"]
            assert artifacts and all(a["fresh"] for a in artifacts)
        binary = target / "debug" / ("probe.exe" if os.name == "nt" else "probe")
        assert subprocess.check_output([binary]).strip() == b"42"
        src.write_text("fn main() { unknown(); }")
        out, _ = invoke("jit", "check", "--message-format=json", fail=True)
        messages = list(map(json.loads, out.splitlines()))
        assert any(m["reason"] == "compiler-message" and
                   (m["message"]["code"] or {}).get("code") == "E0425" for m in messages)
        assert messages[-1] == {"reason": "build-finished", "success": False}
        edit(3)
        invoke("jit", "check")
        invoke("jit", "build")
        assert subprocess.check_output([binary]).strip() == b"43"

        # Cargo can replace the workspace compiler. The wrapper must see
        # the compilation itself, even when the daemon has a warm worker.
        if os.name == "nt":
            wrapper = root / "wrapper.exe"
            code = root / "wrapper.rs"
            code.write_text("""
fn main() {
    let mut args = std::env::args_os().skip(1);
    let mut cmd = std::process::Command::new(args.next().unwrap());
    cmd.args(args);
    if cmd.get_args().any(|a| a == "probe") {
        std::fs::write("wrapper.log", cmd.get_args().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" ")).unwrap();
    }
    std::process::exit(cmd.status().unwrap().code().unwrap_or(1));
}
""")
            subprocess.run([env["RUSTC"], code, "-o", wrapper], env=env, check=True)
        else:
            wrapper = root / "wrapper"
            wrapper.write_text('#!/bin/sh\necho "$@" >> wrapper.log\nexec "$@"\n')
            wrapper.chmod(0o700)
        env["RUSTC_WRAPPER"] = str(wrapper)
        edit(7)
        _, wrapped = invoke("jit", "check")
        assert "native pid=" not in wrapped
        assert "--crate-name probe" in (root / "wrapper.log").read_text()
        del env["RUSTC_WRAPPER"]
        edit(3)
        out, _ = invoke("jit", "run")
        assert out.strip() == "43"
        sessions = list((target / "jit-daemon").rglob("query-cache.bin"))
        assert sessions and all(not p.parent.name.endswith("-working") for p in sessions)
        for file in sessions:
            assert all((file.parent / name).stat().st_size > 0
                       for name in ("work-products.bin", "dep-graph.bin", "query-cache.bin"))
        invoke("jit", "daemon", "stop")
        edit(4)
        out, restart = invoke("jit", "run")
        assert out.strip() == "44" and "query_cache=disk" in restart, restart
        edit(5)
        out, live = invoke("jit", "run")
        assert out.strip() == "45" and "query_cache=memory" in live, live
        invoke("jit", "daemon", "stop")
        # A stale format header must force recomputation, even when the
        # graph is intact and the caller edited only one function.
        for file in (target / "jit-daemon").rglob("query-cache.bin"):
            with file.open("r+b") as cache:
                cache.write(b"BAD!")
        edit(8)
        out, invalid = invoke("jit", "run")
        assert out.strip() == "48" and "query_cache=disk" not in invalid, invalid
        invoke("jit", "daemon", "stop")
        env["CARGO_JIT_PERSIST_QUERIES"] = "0"
        edit(6)
        out, disabled = invoke("jit", "run")
        assert out.strip() == "46" and "query_cache=disk" not in disabled, disabled
        print("Cargo artifacts, worker reuse, diagnostics and query cache restart passed")
    finally:
        invoke("jit", "daemon", "stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory), args.cargo.resolve(), args.daemon.resolve())
