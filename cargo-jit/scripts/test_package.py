"""Small release fixtures, independent of the bootstrap build and host OS."""
from pathlib import Path
import subprocess
import shutil
import sys
import tarfile
import tempfile
import unittest
import zipfile


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "dist"

    def stage(self, target):
        self.target = target
        windows = "windows" in target
        exe = ".exe" if windows else ""
        ext = "dll" if windows else "dylib" if "apple" in target else "so"
        self.driver = "sys/bin/rustc_driver-1.dll" if windows else f"sys/lib/librustc_driver-1.{ext}"
        self.runtime = Path("sys/lib/rustlib") / target
        self.backend = self.runtime / f"codegen-backends/rustc_codegen_cranelift-1.{ext}"
        self.cargo = self.root / f"cargo{exe}"
        for path in [
            self.cargo, f"sys/bin/rustc{exe}", f"release/jit-daemon{exe}",
            self.driver,
            self.runtime / "lib/libstd-1.rlib", self.runtime / "lib/libproc_macro.rlib",
            self.backend, "sys/lib/rustlib/rustc-src/rust/private.txt",
        ]:
            file = self.root / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"fixture")
        link = self.root / "sys/lib/rustlib/src"
        if sys.platform != "win32" and not link.exists():
            link.symlink_to(link.parent / "rustc-src", target_is_directory=True)

    def package(self, version="v1.0.0"):
        return subprocess.run(
            [sys.executable, Path(__file__).with_name("package-release.py"),
             "--version", version, "--target", self.target,
             "--sysroot-dir", self.root / "sys", "--jit-target-dir", self.root,
             "--cargo-bin", self.cargo, "--out-dir", self.out],
            text=True, capture_output=True, timeout=30,
        )

    def test_native_archives_exclude_checkout(self):
        targets = [f"{arch}-{host}" for arch in ("x86_64", "aarch64")
                   for host in ("unknown-linux-gnu", "apple-darwin", "pc-windows-msvc")]
        for target in targets:
            with self.subTest(target=target):
                if (self.root / "sys").exists():
                    shutil.rmtree(self.root / "sys")
                self.stage(target)
                result = self.package()
                self.assertEqual(result.returncode, 0, result.stderr)
                if "windows" in target:
                    with zipfile.ZipFile(next(self.out.glob(f"*-{target}.zip"))) as archive:
                        names = archive.namelist()
                else:
                    with tarfile.open(next(self.out.glob(f"*-{target}.tar.gz"))) as archive:
                        names = archive.getnames()
                for path in (self.backend, self.driver):
                    member = Path(path).relative_to("sys").as_posix()
                    self.assertIn(f"cargo-jit-v1.0.0-{target}/{member}", names)
                self.assertFalse(any("private.txt" in name or "rustlib/src" in name for name in names))
                self.assertFalse(any(path.is_dir() for path in self.out.iterdir()))

    def test_invalid_input_preserves_previous_release(self):
        self.stage("x86_64-unknown-linux-gnu")
        self.assertEqual(self.package().returncode, 0)
        files = {path: path.read_bytes() for path in self.out.iterdir()}
        (self.root / self.backend).unlink()
        self.assertIn("incomplete sysroot", self.package().stderr)
        self.assertIn("invalid release label", self.package("../../other").stderr)
        self.assertEqual(files, {path: path.read_bytes() for path in self.out.iterdir()})


if __name__ == "__main__":
    unittest.main()
