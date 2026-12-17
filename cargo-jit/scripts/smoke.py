"""Run against the two built forks. Pass --resident with a matching JIT sysroot."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    cargo = args.cargo.resolve()
    env = dict(os.environ, CARGO_JIT_WORKERS="2", CARGO_JIT_DAEMON=str(args.daemon.resolve()))
    backend = [] if args.resident else ["--llvm"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        env["CARGO_TARGET_DIR"] = str(root / "target")
        (root / "src").mkdir()
        (root / "dep/src").mkdir(parents=True)
        (root / "Cargo.toml").write_text(
            '[package]\nname="sample"\nversion="0.1.0"\nedition="2024"\n'
            '[workspace]\nmembers=["dep"]\n[dependencies]\ndep={path="dep"}\n'
        )
        (root / "dep/Cargo.toml").write_text(
            '[package]\nname="dep"\nversion="0.1.0"\nedition="2024"\n'
        )
        lib = root / "dep/src/lib.rs"
        lib.write_text("pub fn value() -> i32 { 10 }\n")
        source = root / "src/main.rs"
        program = """
fn main() {
    println!("value={}", dep::value());
    println!("env={}", option_env!("JIT_SAMPLE_ENV").unwrap_or("absent"));
}
#[test] fn fixture() { assert_eq!(std::fs::read_to_string("fixture").unwrap(), "ok"); }
#[test] fn check() { assert_eq!(dep::value(), 11); }
"""
        source.write_text(program)
        fixture = root / "fixture"
        fixture.write_text("ok")
        env["JIT_SAMPLE_ENV"] = "present"
        subprocess.run([cargo, "build", "--offline"], cwd=root, env=env, check=True)
        executable = root / "target/debug" / ("sample.exe" if os.name == "nt" else "sample")
        artifact = executable.stat()

        def invoke(cmd, expected, success=True, extra=()):
            result = subprocess.run(
                [cargo, "-vv", "jit", cmd, *backend, *extra],
                cwd=root, env=env, capture_output=True, text=True, timeout=120
            )
            if (result.returncode == 0) != success or expected not in result.stdout + result.stderr:
                raise RuntimeError(result.stdout + result.stderr)
            print(cmd, expected, *[s for s in result.stderr.splitlines() if "[cargo-jit]" in s])
            return result

        try:
            with ThreadPoolExecutor(4) as clients:
                list(clients.map(lambda _: invoke("run", "value=10"), range(4)))
            warm = invoke("run", "value=10")
            expected_hits = 2 if args.resident else 1
            if f"cache_hits={expected_hits} " not in warm.stderr:
                raise RuntimeError("unchanged run missed the cache")
            if not os.path.samestat(artifact, executable.stat()) or executable.stat().st_mtime_ns != artifact.st_mtime_ns:
                raise RuntimeError("JIT capture replaced the regular build output")
            source.write_text(program)
            saved = invoke("run", "value=10")
            if f"cache_hits={expected_hits} " not in saved.stderr:
                raise RuntimeError("an identical save recompiled the target")
            (root / "src/other.rs").write_text("pub const VALUE: i32 = 8;")
            source.write_text('mod other; fn main(){println!("other={}", other::VALUE);}')
            invoke("run", "other=8")
            (root / "src/other").mkdir()
            alternative = root / "src/other/mod.rs"
            alternative.write_text("pub const VALUE: i32 = 9;")
            invoke("run", "found at both", False)
            alternative.unlink()
            source.write_text(program)
            del env["JIT_SAMPLE_ENV"]
            invoke("run", "env=absent")
            invoke("test", "failed", False)
            invoke("test", "failed", False)
            invoke("test", "1 passed", extra=("--", "--skip", "check"))
            invoke("test", "check: test", extra=("--", "--list"))
            prior = lib.stat()
            lib.write_text("pub fn value() -> i32 { 11 }\n")
            os.utime(lib, ns=(prior.st_atime_ns, prior.st_mtime_ns))
            invoke("run", "value=11")
            invoke("test", "2 passed")
            fixture.write_text("bad")
            invoke("test", "1 failed", False)
            fixture.write_text("ok")
            invoke("test", "2 passed")
            if args.resident:
                selective = ("--changed-tests",)
                invoke("test", "2 skipped (clean)", extra=selective)
                source.write_text(program.replace("dep::value(), 11", "dep::value(), 12"))
                failed = invoke("test", "1 failed", False, selective)
                if "1 skipped (clean)" not in failed.stdout:
                    raise RuntimeError("an unrelated test was re-run")
                invoke("test", "1 failed", False, selective)
                source.write_text(program)
                invoke("test", "2 passed", extra=selective)
                # Undo may restore an executable while the compiler still has
                # the failing graph. An unrelated edit must not skip the test
                # which is unchanged relative to that failing graph.
                source.write_text(program.replace("dep::value(), 11", "dep::value(), 12")
                                  .replace('unwrap(), "ok"', 'unwrap(), "ok".to_string()'))
                invoke("test", "1 failed", False, selective)
                source.write_text(program)
                invoke("test", "2 passed", extra=selective)
            source.write_text("""
thread_local! {
    static LOCAL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[test]
fn threads() {
    #[cfg(target_arch = "x86_64")]
    {
        let mut x = 1usize;
        unsafe { core::arch::asm!("add {}, 1", inout(reg) x) }
        assert_eq!(x, 2);
    }
    LOCAL.set(4);
    let id = std::thread::current().id();
    std::thread::spawn(move || {
        assert_ne!(id, std::thread::current().id());
        assert_eq!(LOCAL.get(), 0);
        LOCAL.set(6);
        let mut map = std::collections::HashMap::new();
        map.insert(3, 4);
        assert_eq!(map.get(&3), Some(&4));
    }).join().unwrap();
    assert_eq!(LOCAL.get(), 4);
}
""")
            invoke("test", "1 passed")
            invoke("test", "1 passed")
            source.write_text("fn main() {}\n")
            invoke("test", "0 passed")
            invoke("test", "0 passed")
            source.write_text(program + "#[test] fn invalid(x: usize) {}\n")
            invoke("test", "can not have any arguments", False)
            source.write_text(program + """
fn unused() { let s = String::new(); drop(s); drop(s); }
""")
            rejected = invoke("run", "moved value", False)
            if "value=11" in rejected.stdout:
                raise RuntimeError("user code ran before validation")
            source.write_text(program)
            invoke("run", "value=11")
            # Cargo may rebuild a proc macro under its original filename.
            (root / "mac/src").mkdir(parents=True)
            (root / "mac/Cargo.toml").write_text(
                '[package]\nname="mac"\nversion="0.1.0"\nedition="2024"\n[lib]\nproc-macro=true\n'
            )
            with (root / "Cargo.toml").open("a") as manifest:
                manifest.write('mac={path="mac"}\n')
            source.write_text('fn main(){println!("macro={}", mac::val!());}\n')
            for n in [3, 4, 3]:
                (root / "mac/src/lib.rs").write_text(
                    'extern crate proc_macro; use proc_macro::TokenStream; '
                    '#[proc_macro] pub fn val(_:TokenStream)->TokenStream {'
                    f'"{n}".parse().unwrap()' + '}\n'
                )
                invoke("run", f"macro={n}")
            # Span many pipe reads and JSON frames, including a control-event
            # lookalike and a multibyte character crossing chunk boundaries.
            source.write_text(r'''
fn main() {
    let text = r#"🦀{"event":"ExitCode"}"#.repeat(16384);
    println!("{text}");
    eprintln!("stream-complete");
}
''')
            expected = '🦀{"event":"ExitCode"}' * 16384 + "\n"
            for _ in range(2):
                streamed = invoke("run", "stream-complete")
                if streamed.stdout != expected or "stream-complete" not in streamed.stderr:
                    raise RuntimeError(f"unexpected relayed output, length={len(streamed.stdout)}")
            # Output must be observable before the user program can finish.
            source.write_text("""
fn main() {
    println!("waiting");
    for _ in 0..3000 {
        if std::path::Path::new("go").exists() { return; }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("output was buffered");
}
""")
            with subprocess.Popen([cargo, "jit", "run", *backend], cwd=root,
                                  env=env, stdout=subprocess.PIPE, text=True) as child:
                with ThreadPoolExecutor(1) as pool:
                    try:
                        line = pool.submit(child.stdout.readline).result(timeout=120)
                        if line.strip() != "waiting":
                            raise RuntimeError(f"missing live output: {line!r}")
                        status = subprocess.check_output(
                            [cargo, "jit", "status"], cwd=root, env=env, timeout=4
                        )
                        if json.loads(status)["active_sessions"] < 2:
                            raise RuntimeError("status did not overlap the running program")
                        # The first invocation can finish only after a new
                        # revision of the very same target compiles and runs.
                        source.write_text("""
fn main() {
    println!("overlap={}", dep::value());
}
""")
                        invoke("run", "overlap=11")
                        if child.poll() is not None:
                            raise RuntimeError("requests did not overlap")
                        (root / "go").touch()
                        if child.wait(timeout=15):
                            raise RuntimeError("live output handshake failed")
                    finally:
                        (root / "go").touch()
                        if child.poll() is None:
                            child.kill()
            resumed = invoke("run", "overlap=11")
            if f"cache_hits={expected_hits} " not in resumed.stderr:
                raise RuntimeError("an older completion displaced the new revision")
        finally:
            subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env, timeout=10)


if __name__ == "__main__":
    main()
