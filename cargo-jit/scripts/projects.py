"""Compare normal and JIT test names in isolated copies of the sibling projects."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time


def copy_project(src, dest):
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=src)
    for name in os.fsdecode(files).split("\0"):
        if name and (src / name).is_file():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dest / name)


# Changes are applied only in the throwaway copy. Each scenario names an
# observable failure so a compiler crash cannot satisfy the regression test.
EDITS = {
    "aevia-fmt": [
        ("crates/aevia-fmt/src/lib.rs", "let x = 1 + 2 * 3", "let x = 1 + 2 * 4",
         "formatting_normalises_spacing_without_changing_the_program ... FAILED"),
        ("crates/aevia-syntax/src/token.rs", '"let" => Self::Let', '"lit" => Self::Let',
         "formatting_normalises_spacing_without_changing_the_program ... FAILED"),
    ],
    "rssn-api-model": [
        ("src/dim/units.rs", '"Luminosity"', '"Xuminosity"', "SI base name drift: Luminosity"),
        ("tools/rssn-api-model/src/contract_codegen.rs", 'code.contains("DimFormula::Mul")',
         'code.contains("DimFormula::Xul")', "emits_one_contract_for_signature_and_runtime ... FAILED"),
    ],
}


def check(cargo, workspace, packages, env, backend, edits):
    def run(args, failure=None):
        start = time.monotonic()
        run_env = env.copy()
        if args[0] == "test" and not backend:
            # Compare with the ordinary reference toolchain. A stage1 sysroot
            # built only for resident execution need not contain libtest.
            run_env.pop("RUSTC", None)
            run_env["CARGO_TARGET_DIR"] += "-reference"
        result = subprocess.run(
            [cargo, *args], cwd=workspace, env=run_env, text=True, capture_output=True
        )
        cases = Counter(re.findall(r"^test (.+?) \.\.\. ok$", result.stdout, re.M))
        if failure and result.returncode and failure in result.stdout + result.stderr:
            print("Observed expected failure", failure, flush=True)
            return
        if result.returncode or not cases or failure:
            raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
        print(*args, sum(cases.values()), "passed", round(time.monotonic() - start, 3), "s", flush=True)
        return cases

    try:
        for package in packages:
            args = ["-p", package, "--lib"]
            if workspace.name == "rssn":
                args.append("--no-default-features")
            if package == "rssn":
                args.append("kernel::codec::")
            expected = run(["test", "--locked", *args])
            for phase in ["cold", "warm"]:
                actual = run(["jit", "test", *backend, *args])
                if actual != expected:
                    raise RuntimeError(f"{package} {phase}: missing {expected-actual}, extra {actual-expected}")
            if edits:
                for file, before, after, failure in EDITS.get(package, []):
                    path = workspace / file
                    original = path.read_bytes()
                    stat = path.stat()
                    if before.encode() not in original:
                        raise RuntimeError(f"fixture changed in {file}")
                    command = ["jit", "test", *backend, *args]
                    try:
                        path.write_bytes(original.replace(before.encode(), after.encode(), 1))
                        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                        run(command, failure)
                        run(command, failure)
                    finally:
                        path.write_bytes(original)
                    if run(command) != expected:
                        raise RuntimeError(f"{package} did not recover after editing {file}")
    finally:
        subprocess.run([cargo, "jit", "daemon", "stop"], cwd=workspace, env=env, timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cargo", type=Path)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("--projects", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--root-codec", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for project in ["rssn", "aevia"]:
            copy_project(args.projects / project, root / project)
        suites = {
            "aevia": ["aevia-fmt", "aevia-dim", "aevia-syntax"],
            "rssn": ["rssn-api-model"] + (["rssn"] if args.root_codec else []),
        }
        for project, packages in suites.items():
            env = dict(os.environ, CARGO_JIT_DAEMON=str(args.daemon.resolve()),
                       CARGO_TARGET_DIR=str(root / (project + "-target")),
                       CARGO_PROFILE_TEST_DEBUG="0", CARGO_PROFILE_TEST_OPT_LEVEL="0")
            check(args.cargo.resolve(), root / project, packages, env, [] if args.resident else ["--llvm"], args.edits)
