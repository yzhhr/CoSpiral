"""The actors run their own versions of some modules (actor/): this puts src/ and actor/ together in one tree.

    python3 tools/build_actor.py [FOLDER]        default: build/actor; its src/ goes on the actors' PYTHONPATH"""
import shutil, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
if sys.argv[1:2] in (["-h"], ["--help"]):
    sys.exit(__doc__)
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "build/actor"
if out.exists():
    sys.exit(f"{out} exists: choose another folder or remove it first")
skip = shutil.ignore_patterns("__pycache__")
shutil.copytree(R / "src", out / "src", ignore=skip)
shutil.copytree(R / "actor", out / "src", ignore=skip, dirs_exist_ok=True)
shutil.copytree(R / "configs", out / "configs")
print(out)
