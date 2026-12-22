"""Check that the edited q3_strict.py with default options gives the same run records as the original copy
(out/q3_strict.orig.py.bak) on short horizons. Usage: Q3S_HORIZON=5 python -I -B check_q3_default.py"""
import os, sys, importlib.util, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__)); ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM)
import numpy as np
import q3_strict as new
from importlib.machinery import SourceFileLoader
spec = importlib.util.spec_from_loader("q3_orig", SourceFileLoader("q3_orig", os.path.join(HERE, "out", "q3_strict.orig.py.bak")))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
for args in [("playground", 0, "thompson", 1.0, np.inf), ("playground", 0, "ucb", 1.0, np.inf),
             ("playground", 0, "spectral_both", 1.0, np.inf)]:
    a = [{k: v for k, v in r.items() if k not in ("seconds", "spectral_seconds")} for r in new.job(args)]
    b = [{k: v for k, v in r.items() if k not in ("seconds", "spectral_seconds")} for r in old.job(args)]
    print(args[2], "identical" if json.dumps(a, default=float) == json.dumps(b, default=float) else "DIFFERENT")
