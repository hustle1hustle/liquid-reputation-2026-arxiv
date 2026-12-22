#!/usr/bin/env python3
"""Operator retry after the v2.9 check: larger max_tokens, with and without reasoning_effort low. 5 round-1 prompts each."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, market2
from market2 import Market, OPERATOR, OPMAX
CAND = [("op-glm", "z-ai/glm-5.3-flash", {"reasoning_effort": "low"}, 16000), ("op-glm", "z-ai/glm-5.3-flash", {}, 16000),
        ("op-deepseek41", "deepseek-ai/DeepSeek-V4.1-Flash-1017", {"reasoning_effort": "low"}, 16000),
        ("op-deepseek41", "deepseek-ai/DeepSeek-V4.1-Flash-1017", {}, 16000)]
ok, res = {}, []
def one(a):
    name, i = a
    M = Market("N", "A10K5", 7501 + i, "F", "open2")
    M.meta = {"stage": "v2", "block": "check2", "cell": "check", "seed": 7501, "tier": "F", "mix": "check"}
    M.opv = name
    M.operator(1)
    return M.fails["op_parse"] == 0, M.usd["op"], M.tok["op"], [d["mode"] + ("/NEW" if d["new"] else "") for d in M.oplog[-1]["dec"]]
for name, model, extra, mx in CAND:
    if name in ok:
        continue
    llm.ALIAS[name], llm.EXTRA[name] = model, extra
    OPERATOR[name] = (model, extra); OPMAX[name] = mx
    rs = list(llm.POOL.map(one, [(name, i) for i in range(5)]))
    g = sum(r[0] for r in rs)
    res.append(dict(key=name, model=model, extra=extra, max_tokens=mx, parsed=g, of=5, usd_per_call=sum(r[1] for r in rs) / 5,
                    tokens_per_call=sum(r[2] for r in rs) / 5, decisions=[r[3] for r in rs]))
    print(json.dumps(res[-1]), "ledger", round(llm.spent(), 4), flush=True)
    if g == 5:
        ok[name] = {"id": model, "extra": extra, "max_tokens": mx}
p = os.path.join(llm.OUT, "open_models.json")
o = json.load(open(p)); o["op_fix"] = ok; o["check2"] = res
json.dump(o, open(p, "w"), indent=1)
print("fixed operators:", sorted(ok))
