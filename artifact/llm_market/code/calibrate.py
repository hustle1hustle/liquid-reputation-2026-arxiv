#!/usr/bin/env python3
"""Calibration (PREREG section 6): accuracy and cost of work calls only. No market, no arm outcomes.
usage: calibrate.py <n_rows> <n_tasks_per_skill> kind:model[:frac] ...
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, tasks

SEED = int(os.environ.get("CAL_SEED", 900001))  # calibration seed, never used for a market


def main():
    n_rows, n_tasks = int(sys.argv[1]), int(sys.argv[2])
    llm.EFFORT.update(json.loads(os.environ.get("EFFORT_JSON", "{}")))
    cfgs = []
    for a in sys.argv[3:]:
        p = a.split(":")
        cfgs.append((p[0], p[1], float(p[2]) if len(p) > 2 else 0.35))
    tabs = [tasks.make_table(SEED, k, n_rows) for k in range(tasks.K)]
    jobs = []
    for kind, model, frac in cfgs:
        for k in range(tasks.K):
            for t in range(n_tasks):
                task = tasks.make_task(SEED, k, f"cal{t}", tabs[k])
                s, u = tasks.work_prompt(kind, tabs[k], k, task, frac)
                key = f"cal|{SEED}|{n_rows}|{k}|{task['qid']}|{kind}|{model}|{frac}"
                stub = (lambda task=task, kind=kind: json.dumps(
                    {"answer": task["truth"] + (0 if tasks.h01(kind, task["qid"]) < {"digest": .95, "full": .6, "trunc": .1}[kind] else 7)}))
                f = llm.POOL.submit(llm.work, key, model, s, u, 4000,
                                    {"stage": "calibration", "role": "work", "kind": kind}, stub)
                jobs.append((kind, model, frac, task, f))
    agg = {}
    for kind, model, frac, task, f in jobs:
        r = f.result()
        a = agg.setdefault((kind, model, frac), {"n": 0, "ok": 0, "tin": 0, "tout": 0, "usd": 0.0, "fail": 0})
        a["n"] += 1
        a["ok"] += int(tasks.parse_answer(r["text"]) == task["truth"])
        a["tin"] += r["tin"]; a["tout"] += r["tout"]; a["usd"] += r["usd"]; a["fail"] += int(r["fail"])
    out = []
    for (kind, model, frac), a in agg.items():
        row = {"n_rows": n_rows, "kind": kind, "model": model, "frac": frac, "effort": llm.EFFORT.get(model, llm.EFFORT_DEFAULT), "n": a["n"],
               "acc": round(a["ok"] / a["n"], 3), "mean_in": round(a["tin"] / a["n"]),
               "mean_out": round(a["tout"] / a["n"]), "mean_credits": round(a["usd"] / a["n"] * 1e6, 1),
               "fails": a["fail"]}
        out.append(row)
        print(json.dumps(row))
    with open(os.path.join(llm.OUT, "calibration.jsonl"), "a") as fh:
        for row in out:
            fh.write(json.dumps({**row, "ts": round(time.time())}) + "\n")
    print(f"spend so far ${llm.spent():.4f}")


if __name__ == "__main__":
    main()
