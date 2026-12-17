"""Verify opt-in resident preparation with a matching stage1 RUSTC."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import re
from pathlib import Path
import subprocess
import tempfile
import time


def check(cargo, daemon, root, command):
    source = root / "src/main.rs"
    trace = root / "trace"
    effect = root / "executed"
    source.parent.mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname="watch_probe"\nversion="0.1.0"\nedition="2024"\n'
    )
    env = dict(os.environ, CARGO_JIT_WATCH="1", CARGO_JIT_WORKERS="1",
               CARGO_JIT_TRACE=str(trace), CARGO_JIT_DAEMON=str(daemon),
               CARGO_TARGET_DIR=str(root / "target"))

    def invoke(ok=True, cached=False):
        # A speculative success must never establish a passing test baseline.
        extra = ["--changed-tests"] if command == "test" else []
        result = subprocess.run([cargo, "-vv", "jit", command, *extra], cwd=root, env=env,
                                text=True, capture_output=True, timeout=120)
        if (result.returncode == 0) != ok or cached and "cache_hits=1 " not in result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
        return result.stdout + result.stderr

    def prepare(text, success=True, supersede=None, release=None):
        offset = len(trace.read_text())
        pending = source.with_suffix(".tmp")
        pending.write_text(text)
        pending.replace(source)
        if release is not None:
            release.unlink()
        until = time.monotonic() + 40
        while time.monotonic() < until:
            tail = trace.read_text()[offset:]
            if supersede is not None and "prepare_start" in tail:
                source.write_text(supersede)
                supersede = None
                # Wait for the next preparation. The first job may finish
                # before the second edit on a heavily loaded host.
                while time.monotonic() < until:
                    events = trace.read_text()[offset:]
                    if "prepare_done" in events:
                        offset += events.index("prepare_done") + len("prepare_done")
                        break
                    time.sleep(.01)
                continue
            if "prepare_done" in tail:
                outcome = tail.split("prepare_done", 1)[1]
                assert f"success={str(success).lower()}" in outcome, tail[-1000:]
                assert not effect.exists(), "background compiler ran user code"
                return
            time.sleep(.05)
        raise RuntimeError("no background preparation\n" + trace.read_text()[-1200:])

    program = """
struct Item(u8);
#[inline(never)] fn size() -> usize { std::mem::size_of::<Item>() }
fn main() {
    std::fs::write("executed", size().to_string()).unwrap();
    while std::path::Path::new("hold").exists() {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
#[test] fn probe() { main(); }
"""
    try:
        source.write_text(program)
        edited = program.replace("u8", "u64")
        if command == "run":
            # Save before the first foreground execution returns and before
            # the worker can arm its directory watches.
            hold = root / "hold"
            hold.touch()
            with ThreadPoolExecutor(max_workers=1) as pool:
                running = pool.submit(invoke)
                try:
                    deadline = time.monotonic() + 60
                    while not effect.exists() or not effect.read_bytes():
                        assert not running.done() and time.monotonic() < deadline
                        time.sleep(.01)
                    assert effect.read_text() == "1"
                    effect.unlink()
                    prepare(edited, release=hold)
                    running.result()
                finally:
                    hold.unlink(missing_ok=True)
        else:
            invoke()
            assert effect.read_text() == "1"
            effect.unlink()
            prepare(edited)
        invoke(cached=True)
        assert effect.read_text() == "8"
        effect.unlink()
        # A newer revision must win even if it arrives during preparation.
        revised = program.replace("u8", "[u16; 3]").replace("size().to_string()", "(size() + 1).to_string()")
        prepare(program.replace("u8", "u32"), supersede=revised)
        invoke(cached=True)
        assert effect.read_text() == "7"
        effect.unlink()
        prepare(program + "fn broken() { let x = String::new(); drop(x); drop(x); }", False)
        assert "moved value" in invoke(False)
        assert not effect.exists()
        prepare(program)
        invoke(cached=True)
        assert effect.read_text() == "1"
        assert "snapshot_reused=true" in trace.read_text()
        assert re.search(r"green_hits=[1-9]", trace.read_text())
        print(command, "background preparation and recovery passed")
    finally:
        subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env, timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    for command in ["run", "test"]:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.cargo.resolve(), args.daemon.resolve(), Path(tmp), command)
