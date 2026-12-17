"""Install a temporary rustc proxy beside the real driver and library tree."""
import os
from pathlib import Path
import shutil
import subprocess


def install(root, failure):
    real = Path(os.environ["RUSTC"]).resolve()
    rustc = root / "bin" / real.name
    rustc.parent.mkdir()
    lib = real.parent.parent / "lib"
    if os.name == "nt":
        # Junctions do not require developer mode or administrator privileges.
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", root / "lib", lib], check=True)
        for driver in real.parent.glob("rustc_driver-*.dll"):
            # Hard links change the source DLL's NTFS ChangeTime, which
            # invalidates unrelated concurrent compiler sessions.
            shutil.copyfile(driver, rustc.parent / driver.name)
    else:
        (root / "lib").symlink_to(lib, target_is_directory=True)
    subprocess.run([real, Path(__file__).with_suffix(".rs"), "-o", rustc], cwd=root,
                   env=dict(os.environ, PROBE_RUSTC=str(real), PROBE_FAILURE=failure),
                   check=True, timeout=120)
    return rustc
