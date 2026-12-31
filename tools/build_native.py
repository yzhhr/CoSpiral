"""Compile the C helpers next to the Python modules that load them:  python3 tools/build_native.py
Needs gcc and the numpy headers, x86-64 with AVX2. libwire (training only) also needs the zstd and lz4 libraries; it is left out if that is missing. Run it on the kind of machine that will use the files."""
import subprocess, sys, sysconfig
from pathlib import Path

import numpy

R = Path(__file__).resolve().parents[1]
ext = sysconfig.get_config_var("EXT_SUFFIX")
fast = ["gcc", "-O3", "-march=x86-64-v3", "-fPIC", "-shared", "-pthread", f"-I{R / 'native'}"]
exact = ["gcc", "-O2", "-Wall", "-shared", "-fPIC", "-fno-strict-aliasing", "-I" + sysconfig.get_paths()["include"], "-I" + numpy.get_include()]
JOBS = [("libpackrows.c", "src/libpackrows.so", fast), ("liblean.c", "src/liblean.so", fast), ("libmerge.c", "src/libmerge.so", fast),
        ("libwire.c", "src/libwire.so", fast), ("libmergemany.c", "actor/rldist/libmergemany.so", fast),
        ("spire_native.c", f"src/spire/_native{ext}", exact)]
for src, dst, cmd in JOBS:
    wire = src == "libwire.c"
    r = subprocess.run([*cmd, str(R / "native" / src), "-o", str(R / dst), *(["-Wl,--no-undefined", "-l:libzstd.so.1", "-l:liblz4.so.1"] if wire else [])], check=not wire)
    if r.returncode:
        (R / dst).unlink(missing_ok=True)
        print("not built (only needed for training):", dst)
        continue
    print("built", dst)
