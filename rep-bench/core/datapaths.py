"""Where the harness finds its data. No path in this package points outside the package.

Synthetic world ("playground" on the command line): reads data/synthetic/ in this package. Public, CC BY 4.0.

Forest world: needs the pseudonymized REP Web invite forest, which is NOT part of this package.
Give its directory in one of two ways (every script in the package accepts both):

    python some_script.py ... --data-dir /path/to/rep_web
    REP_BENCH_DATA_DIR=/path/to/rep_web python some_script.py ...

The directory must hold nodes_user.parquet and edges_invited_by.parquet. Two analyses also need the
as-of label files (labels_asof_<week>.parquet); give them with --aux-dir or REP_BENCH_AUX_DIR.

Scripts that run both worlds in one call (core/q1_static.py, core/dyn.py q3 | q4, and the analysis scripts that
read their outputs) take REP_BENCH_WORLDS=playground to run the synthetic world only.

--data-dir and --aux-dir are read and removed from sys.argv when this module is imported, and copied
into the environment so that worker processes see them.
"""
import os, sys

PKG = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SYNTHETIC = os.path.join(PKG, "data", "synthetic")
CONFIGS = os.path.join(PKG, "configs")
NEED_FOREST = ("the forest world needs the REP Web data, available under a data use agreement. "
               "Pass --data-dir PATH or set REP_BENCH_DATA_DIR (see README.md, section "
               "'What needs the private forest'). The synthetic world runs without it.")
NEED_AUX = ("this analysis needs the as-of label files of the REP Web data, available under a data use "
            "agreement. Pass --aux-dir PATH or set REP_BENCH_AUX_DIR (see README.md).")


def _take(flag, env):
    a = sys.argv
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            os.environ[env] = os.path.abspath(a[i + 1]); del a[i:i + 2]; return
        if x.startswith(flag + "="):
            os.environ[env] = os.path.abspath(x.split("=", 1)[1]); del a[i]; return


_take("--data-dir", "REP_BENCH_DATA_DIR")
_take("--aux-dir", "REP_BENCH_AUX_DIR")


class DataUnavailable(RuntimeError):
    """Raised when a script needs data that are not part of the public package. A plain exception (not
    SystemExit) so that it travels back from multiprocessing workers instead of stalling the pool."""


class _Missing:
    """Stands in for a data directory that was not given: any use stops with the message."""
    def __init__(self, msg): self.msg = msg
    def _stop(self, *a, **k): raise DataUnavailable(self.msg)
    __add__ = __radd__ = __fspath__ = __str__ = _stop


def forest_dir():
    d = os.environ.get("REP_BENCH_DATA_DIR")
    if not d or not os.path.exists(os.path.join(d, "nodes_user.parquet")):
        raise DataUnavailable(NEED_FOREST)
    return d


def forest_file(name):
    return os.path.join(forest_dir(), name)


def forest_prefix():
    """Directory with a trailing separator, or a stand-in that stops with the message on first use."""
    d = os.environ.get("REP_BENCH_DATA_DIR")
    if not d or not os.path.exists(os.path.join(d, "nodes_user.parquet")):
        return _Missing(NEED_FOREST)
    return os.path.join(d, "")


def aux_prefix():
    d = os.environ.get("REP_BENCH_AUX_DIR")
    if not d or not os.path.isdir(d):
        return _Missing(NEED_AUX)
    return os.path.join(d, "")


def worlds(default=("forest", "playground")):
    """Worlds a script that covers both should run: REP_BENCH_WORLDS=playground (or forest), comma-separated.
    Unset: both, in the script's own order. Lets the synthetic half run without the private forest."""
    w = os.environ.get("REP_BENCH_WORLDS")
    if not w:
        return list(default)
    w = [x.strip() for x in w.split(",") if x.strip()]
    bad = [x for x in w if x not in ("forest", "playground")]
    if bad:
        raise SystemExit("REP_BENCH_WORLDS: unknown world " + ", ".join(bad) + " (use forest, playground)")
    return [x for x in default if x in w]


def synthetic_file(name):
    p = os.path.join(SYNTHETIC, name)
    if not os.path.exists(p):
        raise DataUnavailable("synthetic graph file missing: data/synthetic/" + name)
    return p
