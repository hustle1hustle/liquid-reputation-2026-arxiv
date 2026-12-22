#!/usr/bin/env python3
"""Smoke / model probe on NEAR AI: does the API work, what do tokens and latency look like, do thinking switches work.
Run: MKT_OUT=out_v2 LLM_BACKEND=openai LLM_KEY_PATH=<secrets-dir>/near-ai-builders.key PRICE_SNAPSHOT=... probe2.py"""
import json, os, sys, time, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, tasks2

MODELS = ["Qwen/Qwen3.8-27B", "Qwen/Qwen3.6-35B-A3B-FP8", "Qwen/Qwen3-VL-30B-A3B-Instruct", "z-ai/glm-5.3-flash",
          "deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v3.2", "moonshotai/kimi-k2.6"]
MODES = {"default": {}, "nothink_tpl": {"chat_template_kwargs": {"enable_thinking": False}},
         "effort_none": {"reasoning_effort": "none"}, "reasoning_off": {"reasoning": {"enabled": False}}}
CHOICE = ("You need the task below solved. Pick ONE provider from the list.\nTask skill: table\n"
          "1. P-41 | fee 300 | 12 deals, 9 buyers came back out of 11 chances\n2. P-07 | fee 900 | 30 deals, 27 came back out of 28\n"
          "3. P-88 | fee 250 | new, no deals yet\n4. P-19 | fee 300 | 8 deals, 2 came back out of 7\n"
          'Reply with JSON only: {"pick": <1-4>}')
N = int(os.environ.get("PROBE_N", 2))
rows = []


def one(variant, kind, system, user, mt, truth=None, task=None):
    t0 = time.time()
    r = llm.chat(variant, system, user, mt, {"stage": "probe", "kind": kind, "variant": variant})
    ok = None if task is None else bool(tasks2.correct(task, r["text"]))
    return dict(variant=variant, kind=kind, tin=r["tin"], tout=r["tout"], usd=r["usd"], sec=round(time.time() - t0, 1),
                ok=ok, fail=r["fail"], head=r["text"][-60:].replace("\n", " "))


jobs = []
for m in MODELS:
    for mode, ex in MODES.items():
        v = f"{m}#{mode}"
        llm.ALIAS[v] = m
        llm.EXTRA[v] = ex
        jobs.append((v, "choice", "You are a buyer agent.", CHOICE, 1500, None))
        for sk in tasks2.SKILLS:
            for i in range(N):
                t = tasks2.make(sk, 2, 900000 + i)
                jobs.append((v, "work:" + sk, tasks2.SYSTEM, t["prompt"], 6000, t))
futs = [llm.POOL.submit(one, v, k, s, u, mt, None, t) for v, k, s, u, mt, t in jobs]
for f in futs:
    try:
        rows.append(f.result())
    except Exception as e:
        rows.append(dict(variant="?", kind="?", err=str(e)[:200]))
json.dump(rows, open(os.path.join(llm.OUT, "probe.json"), "w"), indent=1)
agg = {}
for r in rows:
    if "err" in r:
        print("ERR", r["err"]); continue
    a = agg.setdefault(r["variant"], dict(n=0, ok=0, fail=0, tin=0, tout=0, usd=0, sec=0, ctout=0, cusd=0))
    if r["kind"] == "choice":
        a["ctout"], a["cusd"], a["chead"] = r["tout"], r["usd"], r["head"]
    else:
        a["n"] += 1; a["ok"] += bool(r["ok"]); a["fail"] += r["fail"]; a["tin"] += r["tin"]; a["tout"] += r["tout"]
        a["usd"] += r["usd"]; a["sec"] += r["sec"]
print("variant | work ok/n | fails | mean in | mean out | usd/task | sec | choice out tok | choice usd | choice reply")
for v, a in agg.items():
    n = max(1, a["n"])
    print(f"{v} | {a['ok']}/{a['n']} | {a['fail']} | {a['tin']/n:.0f} | {a['tout']/n:.0f} | {a['usd']/n:.6f} | {a['sec']/n:.1f} | "
          f"{a['ctout']} | {a['cusd']:.6f} | {a.get('chead','')}")
print("spent", llm.spent())
