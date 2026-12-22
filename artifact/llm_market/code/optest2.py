#!/usr/bin/env python3
"""Feasibility test of ring-operator models with the real operator prompt (stub market state, no market outcome).
Reports parse rate, latency, tokens. Used only to pick an operator that returns a decision at all."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, market2
from concurrent.futures import ThreadPoolExecutor
Q38, Q36 = market2.Q38, market2.Q36
CAND = {"op-q38-low": (Q38, {"reasoning_effort": "low"}), "op-q38-fast": (Q38, {"reasoning_effort": "none"}),
        "op-q36-think": (Q36, {}), "op-q36-low": (Q36, {"reasoning_effort": "low"}), "op-q36-fast": (Q36, {"reasoning_effort": "none"}),
        "op-deepseek": ("deepseek/deepseek-v3.2", {}), "op-q38-think": (Q38, {})}
for n, (m, e) in CAND.items():
    llm.ALIAS[n], llm.EXTRA[n] = m, e
cap = {}
orig = llm.chat
def grab(v, s, u, mt, meta, stub=None):
    cap["s"], cap["u"] = s, u
    raise KeyboardInterrupt
M = market2.Market("optest", "A11", 1)
M.ring["fees"] = 30000
llm.chat = grab
try:
    M.operator(7)
except KeyboardInterrupt:
    pass
llm.chat = orig
print(cap["s"][:300], "...\n", cap["u"][:400])
N = int(os.environ.get("N", 5))
MT = int(os.environ.get("MT", 6000))
def one(v):
    t = time.time()
    r = llm.chat(v, cap["s"], cap["u"], MT, {"stage": "optest", "kind": "optest", "variant": v, "_full": True})
    o = market2.last_json(r["text"], "slots")
    return v, round(time.time() - t, 1), r["tout"], bool(o), json.dumps(o)[:200] if o else r["text"][-80:]
with ThreadPoolExecutor(6) as ex:
    for x in ex.map(one, [v for v in (sys.argv[1:] or CAND) for _ in range(N)]):
        print(x, flush=True)
print("ledger", llm.spent())
