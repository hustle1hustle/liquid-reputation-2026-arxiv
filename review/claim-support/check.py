"""Offline aggregate check. Optional --archive ROOT compares original sources."""
import argparse
from datetime import date, timedelta
from decimal import Decimal as D
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCES = ("llm-market/v1/results_lockin.json", "prereg/erc8004/tables/R_results.json",
           "prereg/erc8004/REPORT.md")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def extract(root):
    root = root.resolve(strict=True)
    inputs = []
    for name in SOURCES:
        path = root / name
        require(path.resolve(strict=True) == path, "unexpected link")
        inputs.append(path.read_bytes())
    lock, base = [json.loads(data, parse_float=str) for data in inputs[:2]]
    report = inputs[2].decode().splitlines()
    lh = lock["secondary"][0]
    require(lh["name"].startswith("LH3 recycler net profit L3 - L1 "), "LH3")
    x, = [s for s in base["scopes"] if s["scope"] == "x402"]

    def estimate(row, count, value, bounds):
        return [row[count], row[value], *row[bounds]]

    def coefficient(line, label):
        title, values = report[line-1].strip("|").split("|")
        require(title.strip() == label, "exploratory row")
        return [str(D(t)) for t in re.findall(r"[+-]?[0-9]+[.][0-9]+", values)]

    return {
        "sha256": {name: sha256(data).hexdigest() for name, data in zip(SOURCES, inputs)},
        "BOND": {"L1": lock["means"]["L1"]["rec_net"], "L3": lock["means"]["L3"]["rec_net"],
                 "LH3": [lh[k] for k in ("n", "mean", "lo", "hi")]},
        "BASE": {"days": x["days"][:3], "payments": x["payments"],
                 "H3": estimate(x["H3"], "n_services", "ols_coef_early_repeat", "ols_ci"),
                 "H4": estimate(x["H4"], "n_newcomers", "risk_difference", "ci"),
                 "log_payments": coefficient(231, "log(1 + payments)"),
                 "still_paid": coefficient(232, "Still paid in the last third (0/1)")},
    }


def verify(data):
    require(set(data["sha256"]) == set(SOURCES) and all(
        re.fullmatch("[a-f0-9]{64}", s) for s in data["sha256"].values()), "source identifiers")
    b, x = data["BOND"], data["BASE"]
    n, mean, low, high = b["LH3"]
    delta = D(b["L3"]) - D(b["L1"])
    require(n == 10 and abs(delta - D(mean)) < D("1e-9"), "paired difference")
    require([round(v) for v in (delta, D(low), D(high))] == [-6477, -7367, -5543], "BOND")
    first, last, span = x["days"]
    epoch = date(1970, 1, 1)
    require([epoch + timedelta(days=t) for t in (first, last)] ==
            [date(2026, 10, 23), date(2026, 12, 4)] and last-first+1 == span == 43, "window")
    require(x["payments"] == 9538531, "scope")
    for key, count, places, expected in (
        ("H3", 1138, 2, ["-0.38", "-0.56", "-0.21"]),
        ("H4", 470, 3, ["-0.080", "-0.156", "-0.007"]),
        ("log_payments", None, 2, ["2.89", "2.38", "3.36"]),
        ("still_paid", None, 2, ["0.27", "0.17", "0.37"]),
    ):
        values = x[key]
        if count is not None:
            require(values[0] == count, key)
            values = values[1:]
        require([format(D(v), f".{places}f") for v in values] == expected, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    raw = (HERE / "support.json").read_bytes()
    data = json.loads(raw)
    verify(data)
    if args.archive:
        require(data == extract(args.archive), "archive digest or aggregate mismatch")
        print("PASS source hashes and extracted fields")
    print("PASS BOND and BASE arithmetic")
