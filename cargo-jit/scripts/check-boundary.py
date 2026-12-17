"""Flag frontend or query engine changes relative to the selected upstream base."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", nargs="?", default="HEAD")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
protected = [
    "compiler/rustc_" + name
    for name in (
        "ast", "ast_lowering", "borrowck", "hir", "hir_analysis", "hir_typeck",
        "infer", "middle", "mir_build", "mir_dataflow", "mir_transform", "parse",
        "query_impl", "query_system", "resolve", "trait_selection", "type_ir",
    )
]


def paths(*command):
    output = subprocess.check_output(["git", *command, "--", *protected], cwd=root)
    return set(output.decode(errors="replace").splitlines())


changed = paths("diff", "--name-only", "--no-renames", args.base)
changed.update(paths("ls-files", "--others", "--exclude-standard"))
if changed:
    raise SystemExit("Review frontend changes before rebasing\n" + "\n".join(sorted(changed)))
print(f"Protected compiler paths unchanged relative to {args.base}")
