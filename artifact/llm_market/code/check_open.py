#!/usr/bin/env python3
"""Addendum v2.9 check before block N: which buyer and operator models parse. Writes <OUT>/open_models.json.
Usage: MKT_OUT=out_v2 LLM_BACKEND=openai LLM_KEY_PATH=... PRICE_SNAPSHOT=... CAP_USD=<10.27 + 0.20> check_open.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, market2
from market2 import Market, REQ, OPERATOR, SK

NB, NO = int(os.environ.get("NB", 200)), int(os.environ.get("NO", 5))
GLM, Q38 = "z-ai/glm-5.3-flash", market2.Q38
BUY = [("deepseek41", "deepseek-ai/DeepSeek-V4.1-Flash-1017", {}), ("deepseek41", "deepseek/deepseek-v4.1-flash", {}),
       ("glm_off", GLM, {"reasoning_effort": "none"}), ("glm_off", GLM, {"enable_thinking": False}),
       ("glm_off", GLM, {"thinking": {"type": "disabled"}})]
res, out = [], {}


def reg(name, model, extra):
    llm.ALIAS[name], llm.EXTRA[name] = model, extra


def buyers(model, extra):
    name = "chk-buyer"
    reg(name, model, extra); REQ[name] = (model, extra, "chk", 60, 60)
    M = Market("N", "A10K5", 7501, "F", "open2")
    M.meta = {"stage": "v2", "block": "check", "cell": "check", "seed": 7501, "tier": "F", "mix": "check"}
    def one(b):
        b = b % len(M.reqs)
        M.reqs[b] = name
        k = SK[b % len(SK)]
        return M.choose(b, k, 1, M.build_list(b, k, M.rl))
    lists_first = [one(b) for b in range(3)]            # three calls first: a dead model costs three calls, not 200
    if all(r[2]["fail"] for r in lists_first):
        return dict(n=3, unparsed=1.0, out=0, fail=3)
    rs = lists_first + list(llm.POOL.map(one, range(3, NB)))
    ok = [r for r in rs if not r[2]["fail"]]
    return dict(n=len(rs), unparsed=sum(r[3] for r in rs) / len(rs), out=sum(r[2]["tout"] for r in ok) / max(1, len(ok)),
                fail=len(rs) - len(ok))


def operators(opname):
    good = 0
    for i in range(NO):
        M = Market("N", "A10K5", 7501 + i, "F", "open2")
        M.meta = {"stage": "v2", "block": "check", "cell": "check", "seed": 7501, "tier": "F", "mix": "check"}
        M.opv = opname
        before = M.fails["op_parse"]
        M.operator(1)
        good += M.fails["op_parse"] == before
    return good


done = set()
for key, model, extra in BUY:
    if key in done:
        continue
    r = buyers(model, extra)
    acc = r["fail"] == 0 and r["unparsed"] <= 0.02 and r["out"] < 40
    res.append(dict(kind="buyer", key=key, model=model, extra=extra, accepted=acc, **r))
    print(res[-1], "ledger", round(llm.spent(), 4), flush=True)
    if acc:
        done.add(key); out[key] = {"id": model, "extra": extra}
ops = {"op-qwen38": OPERATOR["op-qwen38"], "op-glm": (GLM, {})}
for mid in ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek/deepseek-v4.1-flash"):
    ops["op-deepseek41|" + mid] = (mid, {})
okops = []
for name, (model, extra) in ops.items():
    short = name.split("|")[0]
    if short in okops:
        continue
    reg(short, model, extra); OPERATOR[short] = (model, extra)
    g = operators(short)
    res.append(dict(kind="operator", key=short, model=model, parsed=g, of=NO, accepted=g == NO))
    print(res[-1], "ledger", round(llm.spent(), 4), flush=True)
    if g == NO:
        okops.append(short)
        if short == "op-deepseek41":
            out.setdefault("deepseek41", {"id": model, "extra": {}})["op_id"] = model
out["operators"] = okops
out["check"] = res
json.dump(out, open(os.path.join(llm.OUT, "open_models.json"), "w"), indent=1)
print("operators accepted:", okops, "| buyers accepted:", sorted(done))
