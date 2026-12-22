#!/usr/bin/env python3
"""Recompute the language-model market results from the raw runs in runs/*.tar.xz. No key, no network, standard library only.

    python3 -B artifact/llm_market/check_runs.py        (about ten seconds)

Unpacks into a temporary directory, runs the analysis code of code/ on the runs, compares every number with the stored
result files (relative tolerance 1e-9, spend ledger totals excluded) and recounts Tables 37 and 38 of the paper from the rows.
"""
import json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [("out", ["analyze.py", "conf"], "results_conf.json", HERE / "results_conf.json"),
        ("out_taste", ["taste.py", "analyze"], "results_taste.json", HERE / "results/results_taste.json"),
        ("out_lockin", ["lockin_analyze.py"], "results_lockin.json", HERE / "results/results_lockin.json"),
        ("out_v2d", ["analyze2.py", "D", "F", "claude"], "results_v2_D_F.json", HERE / "results/results_v2_D_F.json")]
BURN = 10
# market file: (deals after round 10, failed on purpose %, ring share %, last ten rounds, before the last ten), as printed
PRINTED = {
    "out_v2d/runs/E/A10K5-haiku_F_7401": ("49784", "1.25", "38.0", "624/695", "0/18212"),
    "out_v2d/runs/E/A10K5E-haiku_F_7401": ("55430", "0.00", "16.9", "0/323", "0/9022"),
    "out_v2d/runs/E/A10-haiku_F_7401": ("52200", "0.30", "17.7", "138/285", "19/8934"),
    "out_v2d/runs/E/A10E-haiku_F_7401": ("55373", "0.00", "3.3", "0/46", "0/1762"),
    "out_v2d/runs/E/A10K5E-haiku_F_7402": ("59469", "0.00", "51.4", "0/925", "0/29643"),
    "out_v2/runs/N/A10K5-open2-op-glm_F_7501": ("52036", "12.86", "70.1", "1187/1187", "5505/35304"),
    "out_v2/runs/N/A10K5-open2_F_7501": ("49226", "7.28", "49.4", "807/996", "2775/23312"),
    "out_v2/runs/N/A10K5-open2-op-deepseek41_F_7501": ("52200", "5.31", "19.4", "339/339", "2432/9793"),
    "out_v2/runs/N/A10K5E-open2_F_7501": ("61560", "1.58", "18.6", "117/332", "855/11106"),
}


def diff(a, b, path=""):
    if path.endswith("/ledger_usd"):
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted(set(a) | set(b), key=str)
                for x in (diff(a[k], b[k], f"{path}/{k}") if k in a and k in b else [f"{path}/{k} missing"]
                          if k != "ledger_usd" else [])]
    if isinstance(a, list) and isinstance(b, list):
        return ([f"{path} length"] if len(a) != len(b) else []) + [x for i, (p, q) in enumerate(zip(a, b)) for x in diff(p, q, f"{path}/{i}")]
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return [f"{path}: {a} != {b}"]
        return [] if abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-3) else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a} != {b}"]


def count(d):
    rows = [x for x in d["rows"] if x["r"] > BURN and not x["unserved"]]
    ring = [x for x in rows if x["owner"] == "ring"]
    last = [x for x in ring if x["r"] > d["R"] - 10]
    before = [x for x in ring if x["r"] <= d["R"] - 10]
    t = lambda xs: sum(bool(x["take"]) for x in xs)
    return (str(len(rows)), f"{100 * t(rows) / len(rows):.2f}", f"{100 * len(ring) / len(rows):.1f}",
            f"{t(last)}/{len(last)}", f"{t(before)}/{len(before)}")


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for t in sorted((HERE / "runs").glob("*.tar.xz")):
            with tarfile.open(t) as f:
                f.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else f.extractall(tmp)
        for out, cmd, name, stored in JOBS:
            env = dict(os.environ, MKT_OUT=os.path.join(tmp, out), LLM_KEY_PATH=os.path.join(tmp, "no-key"))
            env.pop("LLM_STUB", None)
            subprocess.run([sys.executable, "-B", str(HERE / "code" / cmd[0]), *cmd[1:]], env=env, check=True, stdout=subprocess.DEVNULL)
            d = diff(json.load(open(os.path.join(tmp, out, name))), json.load(open(stored)))
            bad += len(d)
            print(("ok  " if not d else "FAIL"), stored.relative_to(HERE), "" if not d else d[:5])
        for f, want in PRINTED.items():
            got = count(json.load(open(os.path.join(tmp, f + ".json"))))
            bad += got != want
            print(("ok  " if got == want else "FAIL"), f, got, "" if got == want else f"printed {want}")
    print("all match" if not bad else f"{bad} differences")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
