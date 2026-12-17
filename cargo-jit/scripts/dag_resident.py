"""Reuse an archive process, restart from checkpoints and reject stale inputs."""
import argparse
import os
from pathlib import Path
import re
import signal
import sys
import subprocess
import tempfile
import time


def check(root, cargo, daemon):
    trace = root / "events"
    trace.touch()
    env = dict(os.environ, CARGO_JIT_DAG="1", CARGO_JIT_WORKERS="1",
               CARGO_JIT_DAG_WORKERS="2", CARGO_JIT_THREADS="2", CARGO_JIT_WATCH="0",
               CARGO_JIT_PERSIST="1", CARGO_JIT_DISK_MB="32", CARGO_JIT_DAEMON=str(daemon),
               CARGO_JIT_TRACE=str(trace), CARGO_TARGET_DIR=str(root / "target"))

    def crate(name, dep, body):
        base = root if name == "app" else root / name
        (base / "src").mkdir(parents=True)
        text = f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2024"\n'
        if base == root:
            text += '[workspace]\nmembers=["first","second"]\n'
        if dep:
            prefix = "" if base == root else "../"
            text += f'[dependencies]\n{dep}={{path="{prefix}{dep}"}}\n'
        (base / "Cargo.toml").write_text(text)
        src = base / "src" / ("main.rs" if base == root else "lib.rs")
        src.write_text(body)
        return src

    first = crate("first", None, 'pub fn f()->u32{include!("value.rs")}')
    value = first.with_name("value.rs")
    value.write_text("1")
    crate("second", "first", "pub fn f()->u32{first::f()+10}")
    crate("app", "second", 'fn main(){println!("answer={}",second::f());}')
    store = root / "target/jit-daemon" / ("clif-deps" if os.name == "nt" else "cold-bundles")
    ext = "dll" if os.name == "nt" else "dylib" if sys.platform == "darwin" else "so"

    def run(expected):
        offset = trace.stat().st_size
        r = subprocess.run([cargo, "jit", "run"], cwd=root, env=env, timeout=120,
                           text=True, capture_output=True)
        events = trace.read_bytes()[offset:].decode()
        assert r.returncode == 0 and f"answer={expected}\n" in r.stdout, (r.stderr, events)
        return events

    def stop():
        subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env, timeout=15, check=True)

    def workers(events):
        return {crate: int(pid) for crate, pid in re.findall(
            r"dag_start crate=(\w+) .*?worker=(\d+)", events)}

    try:
        initial = workers(run(11))
        assert set(initial) == {"first", "second"}
        stamp = value.stat()
        value.write_text("2")
        os.utime(value, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        edit = run(12)
        assert workers(edit) == initial and edit.count("reused=true threads=") == 2, edit
        if sys.platform == "linux":
            pid = initial["first"]
            assert b"--archive-worker" in Path(f"/proc/{pid}/cmdline").read_bytes()
            os.kill(pid, signal.SIGKILL)
            deadline = time.monotonic() + 5
            while Path(f"/proc/{pid}/cmdline").read_bytes():
                assert time.monotonic() < deadline
                time.sleep(.01)
            value.write_text("3")
            recovered = workers(run(13))
            assert recovered["first"] != pid and recovered["second"] == initial["second"]
            # Freeze the live compiler before dispatch. Kill it while the
            # request is in flight, then prove the daemon did not replay it.
            pid = recovered["first"]
            assert b"--archive-worker" in Path(f"/proc/{pid}/cmdline").read_bytes()
            offset = trace.stat().st_size
            value.write_text("5")
            os.kill(pid, signal.SIGSTOP)
            try:
                request = subprocess.Popen([cargo, "jit", "run"], cwd=root, env=env,
                                           text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                deadline = time.monotonic() + 15
                while workers(trace.read_bytes()[offset:].decode()).get("first") != pid:
                    assert time.monotonic() < deadline and request.poll() is None
                    time.sleep(.01)
            finally:
                os.kill(pid, signal.SIGKILL)
            stdout, stderr = request.communicate(timeout=30)
            assert request.returncode and "answer=" not in stdout, (stdout, stderr)
            assert trace.read_bytes()[offset:].count(b"dag_start crate=first ") == 1
            assert set(workers(run(15))) == {"first", "second"}
        else:
            value.write_text("5")
            assert workers(run(15)) == initial
        stop()
        assert list(store.glob("archive_*.jit"))
        restored = run(15)
        assert not workers(restored) and restored.count("dag_checkpoint_hit") == 2, restored
        assert "cold_link_async" not in restored, restored
        stop()
        # A stale library must not be loaded even when all rlibs are sound.
        for bundle in store.glob(f"cold_bundle_*.{ext}"):
            bundle.write_bytes(b"broken")
        relink = run(15)
        assert not workers(relink) and "cold_link_async" in relink, relink
        stop()
        # The old dependency report and parent token must both be checked.
        value.write_text("4")
        assert set(workers(run(14))) == {"first", "second"}
        stop()
        for archive in store.glob("archive_*.jit"):
            with archive.open("r+b") as f:
                f.seek(-1, os.SEEK_END)
                last = f.read(1)[0]
                f.seek(-1, os.SEEK_END)
                f.write(bytes([last ^ 1]))
        assert set(workers(run(14))) == {"first", "second"}
        stop()
        env.update(CARGO_JIT_SHM="0", CARGO_JIT_DAG_WORKERS="0", CARGO_JIT_PERSIST="0")
        assert set(workers(run(14))) == {"first", "second"}
        print("archive affinity, restart, invalidation, corruption and fallback passed")
    finally:
        stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), args.cargo.resolve(), args.daemon.resolve())
