"""Check metadata pipelining, incremental cuts, failure recovery and edit/undo."""
import argparse
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import time


def check(root, cargo, daemon):
    trace = root / "trace"
    env = dict(os.environ, CARGO_JIT_DAG="1", CARGO_JIT_WORKERS="1",
               CARGO_JIT_THREADS="4", CARGO_JIT_DAEMON=str(daemon),
               CARGO_JIT_TRACE=str(trace), CARGO_TARGET_DIR=str(root / "target"))

    def crate(name, deps, body):
        directory = root if name == "app" else root / name
        (directory / "src").mkdir(parents=True)
        prefix = "" if name == "app" else "../"
        manifest = f'[package]\nname="{name}"\nversion="0.1.0"\nedition="2024"\n'
        if name == "app":
            manifest += '[workspace]\nmembers=["base","left","right","joiner"]\n'
        manifest += "[dependencies]\n"
        for dep in deps:
            manifest += f'{dep}={{path="{prefix}{dep}"}}\n'
        (directory / "Cargo.toml").write_text(manifest)
        path = directory / "src" / ("main.rs" if name == "app" else "lib.rs")
        path.write_text(body)
        return path

    base = crate("base", [], "pub fn f()->i32 { 3 }")
    left = crate("left", ["base"], "pub fn f()->i32 { base::f()+1 }")
    crate("right", ["base"], "pub fn f()->i32 { base::f()*2 }")
    crate("joiner", ["left", "right"], "pub fn f()->i32 { left::f()+right::f() }")
    original = 'fn main(){println!("result={}",joiner::f());}'
    main = crate("app", ["joiner"], original)
    trace.touch()

    def run(expected, rebuilt=None):
        offset = trace.stat().st_size
        result = subprocess.run([cargo, "-vv", "jit", "run"], cwd=root, env=env,
                                text=True, capture_output=True, timeout=120)
        events = trace.read_bytes()[offset:].decode()
        if expected is None:
            assert result.returncode and "moved value" in result.stderr, result.stderr
            assert "result=" not in result.stdout
        else:
            assert result.returncode == 0 and f"result={expected}\n" in result.stdout, (
                result.stdout, result.stderr, events)
        if rebuilt is not None:
            starts = [line.split("crate=")[1].split()[0] for line in events.splitlines()
                      if "dag_start" in line]
            assert sorted(starts) == sorted(rebuilt), events
        return events

    try:
        all_libs = ["base", "left", "right", "joiner"]
        events = run(10, all_libs)
        assert events.index("dag_metadata crate=base") < events.index("dag_start crate=left")
        assert "active=2" in events, events
        assert "invoke crate=app" not in run(10, [])
        left.write_text("pub fn f()->i32 { base::f()+2 }")
        run(11, ["left", "joiner"])
        left.write_text("pub fn f()->i32 { base::f()+1 }")
        undo = run(10, [])
        assert "dag_restore crate=left" in undo and "dag_restore crate=joiner" in undo
        left.write_text("pub fn f()->i32 { base::f()+2 }")
        run(11, [])
        base.write_text("pub fn f()->i32 { let x=String::new();drop(x);drop(x);3 }")
        run(None)
        base.write_text("pub fn f()->i32 { 4 }")
        run(14, all_libs)
        main.write_text(original.replace("joiner::f()", "joiner::f()+1"))
        run(15, [])
        main.write_text(original)
        restored = run(14, [])
        assert "revision_restore" in restored and "invoke crate=app" not in restored, restored
        # Restart with deterministic observations so this also exercises
        # default auto routing on machines with very different compile speeds.
        def stop():
            subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env,
                           timeout=15, check=True)

        stop()
        cache = root / "target/jit-daemon"
        history, = cache.glob("schedule-*.json")
        assert sorted(json.loads(history.read_text())) == sorted(all_libs)
        env.pop("CARGO_JIT_DAG")
        history.write_text("{truncated")
        assert "mode=auto graph=false" in run(14, [])
        stop()
        costs = {name: [100, 0] for name in all_libs}
        costs["right"] = [4500, 0]
        history.write_text(json.dumps(costs))
        env["CARGO_JIT_DISK_MB"] = "0"
        events = run(14, all_libs)
        assert "mode=auto graph=true" in events
        assert events.index("dag_start crate=right") < events.index("dag_start crate=left")
        if os.name == "nt":
            # DLLs are pinned until the worker unloads them. The next
            # collector can retire old generations after restart.
            assert "invoke crate=app" not in run(14, [])
        else:
            suffix = "dylib" if sys.platform == "darwin" else "so"
            deadline = time.monotonic() + 10
            while any((cache / "cold-bundles").glob(f"cold_bundle_*.{suffix}")):
                assert time.monotonic() < deadline, "idle bundles were not collected"
                time.sleep(0.05)
            # Reconstruct a discarded bundle without recompiling the graph.
            assert "cold_link_async" in run(14, [])
        stop()
        del env["CARGO_JIT_DISK_MB"]
        history.write_text(json.dumps({key: [ms, 990] for key, (ms, _) in costs.items()}))
        assert "mode=auto graph=false" in run(14, [])
        stop()
        env["CARGO_JIT_DAG"] = "0"
        history.write_text(json.dumps(costs))
        assert "mode=0 graph=false" in run(14, [])
        print("auto routing, priority, corrupt history and manual overrides passed")
        print("diamond, incremental cut, failure recovery and executable undo passed")
    finally:
        subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env, timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), args.cargo.resolve(), args.daemon.resolve())
