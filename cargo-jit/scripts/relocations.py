"""Compare incremental CLIF data and call bindings with ordinary rustc."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def fixture(revision):
    # Identically shaped functions with different constant graphs and code
    # pointers. Reorder definitions, change bytes in place and switch callees.
    order = list(range(96))
    if revision == 1:
        order.reverse()
    if revision == 2:
        order = order[23:] + order[:23]
    result = ["""
#[inline(never)] fn left(x: u32) -> u32 { x + 17 }
#[inline(never)] fn right(x: u32) -> u32 { x + 41 }
struct Entry { text: &'static [&'static str], call: fn(u32) -> u32 }
trait Value { fn value(&self) -> u32; }
impl Value for u32 { fn value(&self) -> u32 { *self } }
static VALUE: &(dyn Value + Sync) = &79u32;
#[cfg_attr(any(windows, target_os = "macos"), repr(align(4096)))]
#[cfg_attr(not(any(windows, target_os = "macos")), repr(align(65536)))]
struct Aligned(u8);
static ALIGNED: Aligned = Aligned(9);
static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(17);
struct Node(&'static str, &'static Node);
static FIRST: Node = Node("first", &SECOND);
static SECOND: Node = Node("second", &FIRST);
"""]
    for i in order:
        index = (i + revision * 29) % 96
        call = "left" if index % 2 else "right"
        result.append(f"""
#[inline(never)] fn f{i}() -> &'static Entry {{
    &Entry {{ text: &["a{index:02}", "b{95 - index:02}"], call: {call} }}
}}
""")
    # Stable nested constants must survive edits to the other functions.
    # Moving the following caller site must update its source coordinates.
    result.append("\n" * (revision * 3))
    result.append("""
#[inline(never)] fn stable() -> &'static [&'static str] { &["one", "two"] }
#[inline(never)] fn nested() -> &'static [&'static [u8]] {
    &[b"prefix", include_bytes!("bytes.bin"), b"suffix"]
}
#[track_caller]
#[inline(never)] fn here() -> (u32, u32) {
    let loc = std::panic::Location::caller();
    (loc.line(), loc.column())
}
#[inline(never)] fn moved() -> (u32, u32) { here() }
""")
    calls = ",".join(f"f{i}" for i in range(96))
    result.append(f"""
static TABLE: [fn() -> &'static Entry; 96] = [{calls}];
fn main() {{
    let address = std::hint::black_box(&ALIGNED) as *const Aligned as usize;
    println!("alignment={{}} value={{}} initial={{}}", address % std::mem::align_of::<Aligned>(), ALIGNED.0,
             COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    println!("stable={{:?}} moved={{:?}}", stable(), moved());
    println!("nested={{:?}}", nested());
    println!("nodes={{}}:{{}}:{{}}", FIRST.0, FIRST.1.0, VALUE.value());
    for (i, f) in TABLE.iter().enumerate() {{
        let entry = f();
        println!("entry={{}}:{{}}:{{}}", entry.text[0], entry.text[1], (entry.call)(i as u32));
    }}
}}
""")
    return "".join(result)


def check(cargo, daemon, root, threads):
    src = root / "src/main.rs"
    src.parent.mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname="relocation_probe"\nversion="0.1.0"\nedition="2024"\n'
    )
    trace = root / "trace"
    native = root / ("native.exe" if os.name == "nt" else "native")
    env = dict(os.environ, CARGO_JIT_WATCH="0", CARGO_JIT_WORKERS="1",
               CARGO_JIT_THREADS=str(threads), CARGO_JIT_TRACE=str(trace),
               CARGO_JIT_DAEMON=str(daemon), CARGO_TARGET_DIR=str(root / "target"))

    def run(*cmd):
        p = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True, timeout=120)
        if p.returncode:
            raise RuntimeError(f"{cmd[0]} exited with {p.returncode}\n{p.stdout}{p.stderr}")
        return p.stdout

    try:
        for i, data in [(0, b"abcd"), (0, b"bcda"), (1, b"abcd"), (2, b"dcba"), (0, b"abcd")]:
            # The second edit changes only an included file, keeping its length.
            if not src.exists() or src.read_text() != fixture(i):
                src.write_text(fixture(i))
            src.with_name("bytes.bin").write_bytes(data)
            run(env["RUSTC"], "--edition=2024", src, "-o", native)
            expected = run(native)
            for _ in range(2):
                result = run(cargo, "jit", "run")
                if result != expected:
                    raise RuntimeError(
                        f"threads={threads} revision={i}\nexpected:\n{expected[:300]}\nactual:\n{result[:500]}"
                    )
        log = trace.read_text()
        assert re.search(r"rebound=[1-9]", log)
        assert re.search(r"shared=[1-9]", log)
        if threads > 1:
            assert re.search(r"replayed=[1-9]", log)
        print(f"threads={threads} matched rustc for all edits and warm runs")
    finally:
        subprocess.run([cargo, "jit", "daemon", "stop"], cwd=root, env=env, timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    args = parser.parse_args()
    for threads in [1, 4]:
        with tempfile.TemporaryDirectory() as tmp:
            check(args.cargo.resolve(), args.daemon.resolve(), Path(tmp), threads)
