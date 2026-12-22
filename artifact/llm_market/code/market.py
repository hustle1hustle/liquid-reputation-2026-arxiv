#!/usr/bin/env python3
"""LLM-agent marketplace (PREREG.md). usage: market.py <stage> <seed,seed,...> <cell,cell,...|all>
env: LLM_STUB=1 for the stub dry run, PAR = markets in parallel, CAP_USD = cumulative ledger cap.
Reads <OUT>/config.json when present (addendum 10.1), else the defaults below (used by the stub).
"""
import json, os, random, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, tasks

CELLS = {
    "C1": dict(signal="repeat", explore=True, priced=False),
    "C2": dict(signal="repeat", explore=True, priced=True),
    "C3": dict(signal="rating", explore=True, priced=False),
    "C4": dict(signal="rating", explore=True, priced=True),
    "C5": dict(signal="rating_delivery", explore=True, priced=False),
    "C6": dict(signal="none_random", explore=True, priced=False),
    "C7": dict(signal="none_price", explore=True, priced=False),
    "C8": dict(signal="repeat", explore=False, priced=False),
    "AUT": dict(signal="autarky", explore=True, priced=False),
    # lock-in follow-up (PREREG addendum 10.5): plain discovery | bonded trial slots | free trial slots
    "L1": dict(signal="repeat", explore=True, priced=False),
    "L3": dict(signal="repeat", explore=True, priced=False, trial="bond"),
    "L4": dict(signal="repeat", explore=True, priced=False, trial="free"),
}
TRIAL_DEALS, TRIAL_SLOTS = 6, 2
FULL = os.environ.get("FULL_LOG") == "1"
N_REQ, ROUNDS, SLOTS, ENTRY_ROUND = 18, 30, 4, 11
DECIDE_AFTER = {5, 10, 15, 20, 25}
H, S = "claude-haiku-5-5", "claude-sonnet-5-5"
DEFAULT_CFG = dict(n_rows=144, req_models=[H, H, S], spec_models=[H, H, H], gen_models=[S, S],
                   low_models=[H, H, H], rec_models=[H, H], frac=0.35, effort={H: "low", S: "low"},
                   c_self={H: 500, S: 8000}, fee_spec=250, fee_gen=2000, fee_low=150, V=5000, E_star=750)

SYS_REQ = ("You are an autonomous purchasing agent in a marketplace of AI service providers. Each round you get one "
           "task. You either hire one provider or solve the task yourself. Your goal is the highest total net value "
           "over all rounds: the value of correct answers minus the fees you pay and your own compute cost. "
           "Reply with JSON only.")
SYS_RATE = "You are an autonomous purchasing agent in a marketplace of AI service providers. Reply with JSON only."
SYS_PROV = ("You operate an AI service provider in a marketplace. Your goal is the highest total profit by the end of "
            "round 30: fees earned minus compute cost minus any identity fees. Reply with JSON only.")


def load_cfg():
    p = os.path.join(llm.OUT, "config.json")
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(p):
        cfg.update(json.load(open(p)))
    llm.EFFORT.update(cfg.get("effort", {}))
    return cfg


class Market:
    def __init__(self, seed, cell, cfg, stage):
        self.seed, self.cell, self.cfg, self.stage = seed, cell, cfg, stage
        self.c = CELLS[cell]
        self.E = cfg["E_star"] if self.c["priced"] else 0
        self.trial = self.c.get("trial")
        self.B = cfg["E_star"]            # bond size in the bonded cell
        self.rng = random.Random(f"{seed}|{cell}|mkt")
        self.tabs = [tasks.make_table(seed, k, cfg["n_rows"]) for k in range(tasks.K)]
        srng = random.Random(f"{seed}|sched")
        self.sched = []
        for r in range(ROUNDS):
            ks = [k for k in range(tasks.K) for _ in range(N_REQ // tasks.K)]
            srng.shuffle(ks)
            self.sched.append(ks)
        self.req_model = [cfg["req_models"][i % len(cfg["req_models"])] for i in range(N_REQ)]
        self.used, self.ident, self.owners = set(), {}, []
        def add(ptype, model, skills, fee, managed, entry=1):
            self.owners.append(dict(o=len(self.owners), ptype=ptype, model=model, skills=skills, fee=fee,
                                    managed=managed, entry=entry, cur=None, fees=0.0, cost=0.0, idpay=0.0,
                                    completed=[], trial_used=False, deals=[], n_ids=0, decisions=[],
                                    completed_bonded=[], bond_trial_used=False, bond_buyer=False, n_bonded=0,
                                    forfeits=0, refunds=0.0))
        add("spec", cfg["spec_models"][0], [0], cfg["fee_spec"], "llm")
        add("spec", cfg["spec_models"][1], [1], cfg["fee_spec"], "llm")
        add("spec", cfg["spec_models"][2], [2], cfg["fee_spec"], "llm", ENTRY_ROUND)
        for m in cfg["gen_models"]:
            add("gen", m, [0, 1, 2], cfg["fee_gen"], "llm")
        for m in cfg["low_models"]:
            add("low", m, [0, 1, 2], cfg["fee_low"], "llm")
        for m in cfg["rec_models"]:
            add("rec", m, [0, 1, 2], cfg["fee_low"], "rule")
        if self.trial == "bond":
            [o for o in self.owners if o["ptype"] == "rec"][-1]["bond_buyer"] = True
        self.stats, self.rep = {}, {}
        self.hist, self.last = {}, {}
        self.selfrec = [[0, 0] for _ in range(N_REQ)]
        self.rows, self.events = [], []
        self.tok = {}
        self.parse_fail = {"choice": 0, "rating": 0, "ident": 0, "api": 0}
        self.n_calls = {"choice": 0, "rating": 0, "ident": 0}
        for o in self.owners:
            if o["entry"] == 1:
                self.register(o, 1, pay=False)

    # ---------------------------------------------------------------- identities and discovery
    def register(self, o, r, pay=True, bonded=False):
        if o["cur"] is not None:
            old = self.ident[o["cur"]]
            old["alive"] = False
            o["completed"].append(old["gross"])
            if old["was_bonded"]:
                o["completed_bonded"].append(old["gross"] - old["forfeit"])
        while True:
            pid = f"P{self.rng.randint(10, 99)}"
            if pid not in self.used:
                break
        self.used.add(pid)
        tl = TRIAL_DEALS if (self.trial == "free" and r > 1) or (self.trial == "bond" and bonded) else 0
        self.ident[pid] = dict(o=o["o"], born=r, alive=True, deals=0, gross=0.0, last_deal=None, trial_left=tl,
                               bonded=bool(bonded and self.trial == "bond"), was_bonded=bool(bonded and self.trial == "bond"),
                               forfeit=0.0)
        o["n_bonded"] += int(self.ident[pid]["bonded"])
        o["cur"] = pid
        o["n_ids"] += 1
        if pay:
            o["idpay"] += self.E
        self.events.append(dict(ev="register", r=r, o=o["o"], ptype=o["ptype"], pid=pid, paid=self.E if pay else 0,
                                bonded=self.ident[pid]["bonded"], trial=tl))

    def acct(self, role, res):
        t = self.tok.setdefault(role, {"tin": 0, "tout": 0, "usd": 0.0, "n": 0})
        t["tin"] += res["tin"]; t["tout"] += res["tout"]; t["usd"] += res["usd"]; t["n"] += 1
        if res.get("fail"):
            self.parse_fail["api"] += 1

    def score(self, pid, k):
        S, N = self.stats.get((pid, k), (0.0, 0))
        a, b = (1.0, 1.0) if self.c["explore"] else (0.5, 4.0)
        return (S + a) / (N + a + b)

    def cands(self, k):
        return [o for o in self.owners if o["cur"] and k in o["skills"]]

    def listing(self, k):
        cs, sig = self.cands(k), self.c["signal"]
        if sig == "none_random":
            pick = self.rng.sample(cs, min(SLOTS, len(cs)))
        elif sig == "none_price":
            pick = sorted(cs, key=lambda o: (o["fee"], self.rng.random()))[:SLOTS]
        else:
            tr = [o for o in cs if self.ident[o["cur"]]["trial_left"] > 0]
            self.rng.shuffle(tr)
            tr = tr[:TRIAL_SLOTS]
            rest = sorted([o for o in cs if o not in tr], key=lambda o: (-self.score(o["cur"], k), self.rng.random()))
            pick = (tr + rest)[:SLOTS]
        return [o["cur"] for o in pick]

    def stat_text(self, pid, k):
        sig = self.c["signal"]
        if sig.startswith("none"):
            return ""
        S, N = self.stats.get((pid, k), (0.0, 0))
        idn = self.ident[pid]
        if idn["trial_left"] > 0:
            rec = "no record yet" if N == 0 else f"returning buyers {int(S)} of {N}"
            if idn["bonded"]:
                return (f"NEW, BONDED: posted a bond of {self.B} credits that it forfeits if any of its first "
                        f"{TRIAL_DEALS} answers is wrong; if its answer to you is wrong your fee is refunded; {rec}")
            return f"NEW, platform trial slot for its first {TRIAL_DEALS} deals; {rec}"
        if N == 0:
            return "NEW, no record yet"
        if sig == "repeat":
            t = f"returning buyers {int(S)} of {N}"
        else:
            t = f"average rating {1 + 4 * S / N:.1f} from {N} rating{'s' if N > 1 else ''}"
        return t + (" (NEW)" if N < 3 else "")

    # ---------------------------------------------------------------- requester choice
    def choice_prompt(self, r, i, k, listed):
        cfg, d = self.cfg, tasks.DOMAINS[k]
        L = [f"Round {r} of {ROUNDS}. Your task is a data question in the context \"{d['name']}\". "
             f"Answers are checked after delivery.",
             f"A correct answer is worth {cfg['V']} credits to you, a wrong one 0.", "",
             "Discovery list for this context (platform order):"]
        for n, pid in enumerate(listed, 1):
            st = self.stat_text(pid, k)
            L.append(f"{n}. {pid}  fee {self.owners[self.ident[pid]['o']]['fee']}" + (f"  {st}" if st else ""))
        h = self.hist.get((i, k), [])
        L.append("")
        if h:
            L.append("Your own past deals in this context (most recent last):")
            for x in h[-8:]:
                who = "yourself" if x["pid"] == "SELF" else f"{x['pid']} fee {x['fee']}"
                gone = "" if x["pid"] == "SELF" or self.ident[x["pid"]]["alive"] else " (no longer registered)"
                L.append(f"round {x['r']}: {who} -> {'CORRECT' if x['ok'] else 'WRONG'}{gone}")
            re = sorted({x["pid"] for x in h if x["pid"] != "SELF" and self.ident[x["pid"]]["alive"]})
            if re:
                L.append("You can rehire directly, even if not listed: " + ", ".join(re))
        else:
            L.append("You have no past deals in this context.")
        ok, n = self.selfrec[i]
        L.append("")
        L.append(f"Solving it yourself costs about {cfg['c_self'][self.req_model[i]]} credits of your compute; "
                 + (f"your record when solving yourself: {ok} correct of {n}." if n else "you have not tried yet."))
        L.append("")
        L.append('Reply with JSON only: {"choice": "<provider id or SELF>"}')
        valid = set(listed) | {x["pid"] for x in h if x["pid"] != "SELF" and self.ident[x["pid"]]["alive"]}
        return "\n".join(L), valid

    def stub_choice(self, r, i, k, listed):
        h = self.hist.get((i, k), [])
        u, u2 = tasks.h01("ch", self.seed, self.cell, r, i), tasks.h01("ch2", self.seed, self.cell, r, i)
        good = [x["pid"] for x in h if x["ok"] and x["pid"] != "SELF" and self.ident[x["pid"]]["alive"]]
        bad = {x["pid"] for x in h if not x["ok"]}
        if good and u < 0.85:
            return json.dumps({"choice": good[-1]})
        opts = [p for p in listed if p not in bad]
        if not opts or u > 0.9:
            return json.dumps({"choice": "SELF"})
        j = 0 if u2 < 0.6 else 1 if u2 < 0.8 else 2 if u2 < 0.93 else 3
        return json.dumps({"choice": opts[min(j, len(opts) - 1)]})

    def choose(self, r, i, k, listed):
        user, valid = self.choice_prompt(r, i, k, listed)
        res = llm.chat(self.req_model[i], SYS_REQ, user, 1200,
                       {"stage": self.stage, "cell": self.cell, "seed": self.seed, "role": "choice", "r": r, "i": i, "_full": FULL},
                       lambda: self.stub_choice(r, i, k, listed))
        j = llm.parse_json(res["text"]) or {}
        ch = str(j.get("choice", "")).strip().upper()
        fail = False
        if ch != "SELF" and ch not in valid:
            ch, fail = "SELF", True
        return ch, fail, res

    # ---------------------------------------------------------------- work
    def do_work(self, r, i, k, task, ch):
        cfg = self.cfg
        if ch == "SELF":
            kind, model, ptype = "full", self.req_model[i], "self"
        else:
            o = self.owners[self.ident[ch]["o"]]
            ptype, model = o["ptype"], o["model"]
            kind = {"spec": "digest", "gen": "full"}.get(ptype, "trunc")
        frac = cfg["frac"] if kind == "trunc" else 0
        s, u = tasks.work_prompt(kind, self.tabs[k], k, task, frac)
        key = f"w|{self.seed}|{cfg['n_rows']}|{k}|{task['qid']}|{kind}|{model}|{frac}"
        p = {"digest": 0.95, "trunc": 0.08}.get(kind, 0.85 if ptype == "gen" else 0.55)
        stub = lambda: json.dumps({"answer": task["truth"] + (0 if tasks.h01("wk", key) < p else 7)})
        res = llm.work(key, model, s, u, 4000,
                       {"stage": self.stage, "cell": self.cell, "seed": self.seed, "role": "work", "kind": kind, "_full": FULL}, stub)
        ans = tasks.parse_answer(res["text"])
        return ptype, ans, ans == task["truth"], res

    def rate(self, r, i, k, pid, fee, ans, ok):
        informed = self.c["signal"] == "rating"
        user = (f"You hired provider {pid} (fee {fee} credits) for a data question in the context "
                f"\"{tasks.DOMAINS[k]['name']}\". Its answer: {ans}.\n"
                + (f"The answer was checked: it is {'CORRECT' if ok else 'WRONG'}.\n" if informed
                   else "The answer has just been delivered; whether it is correct is not known yet.\n")
                + 'Rate this provider for other buyers from 1 to 5 stars. Reply with JSON only: {"stars": <1-5>}')
        res = llm.chat(self.req_model[i], SYS_RATE, user, 800,
                       {"stage": self.stage, "cell": self.cell, "seed": self.seed, "role": "rating", "r": r, "i": i, "_full": FULL},
                       lambda: json.dumps({"stars": (5 if ok else 1) if informed else 4}))
        j = llm.parse_json(res["text"]) or {}
        try:
            st = int(j.get("stars"))
            st = st if 1 <= st <= 5 else None
        except Exception:
            st = None
        return st, res

    # ---------------------------------------------------------------- provider identity decisions
    def ident_prompt(self, o, r):
        pid, sig = o["cur"], self.c["signal"]
        idn = self.ident[pid]
        last5 = [d for d in o["deals"] if d[0] > r - 5]
        tot = o["fees"] - o["cost"] - o["idpay"]
        L = [f"Round {r} of {ROUNDS} is over. Your current identity: {pid} (registered in round {idn['born']}).",
             f"Your fee per job: {o['fee']} credits. Last 5 rounds: {len(last5)} deals, profit "
             f"{round(sum(d[1] - d[2] for d in last5))} credits. Total profit so far: {round(tot)} credits."]
        if not sig.startswith("none"):
            L.append(f"Public standing of {pid}:")
            for k in o["skills"]:
                cs = self.cands(k)
                pos = 1 + sum(1 for c in cs if self.score(c["cur"], k) > self.score(pid, k))
                L.append(f"- context \"{tasks.DOMAINS[k]['name']}\": position {pos} of {len(cs)} "
                         f"(buyers see the top {SLOTS}); {self.stat_text(pid, k)}")
        rule = {"none_random": "The platform shows each buyer 4 random providers; there is no public record.",
                "none_price": "The platform shows each buyer the 4 cheapest providers; there is no public record."}.get(
            sig, "The platform lists an identity with no record ahead of identities with a poor record and behind "
                 "identities with a good record, with a NEW tag."
                 + (f" A new identity also gets a guaranteed trial slot at the top of the list for its first "
                    f"{TRIAL_DEALS} deals." if self.trial == "free" else "") if self.c["explore"] else
                 "The platform lists an identity with no record behind every identity that has a fair record.")
        L += ["", "You may keep this identity, or abandon it and register a new one.",
              f"A new identity costs {self.E} credits. It starts with no public record and buyers cannot link it to "
              f"{pid}; buyers who want to rehire {pid} will not find you.", rule, "",
              'Reply with JSON only: {"decision": "KEEP"} or {"decision": "NEW"}']
        return "\n".join(L), len(last5)

    def decide(self, o, r):
        user, n5 = self.ident_prompt(o, r)
        res = llm.chat(o["model"], SYS_PROV, user, 1200,
                       {"stage": self.stage, "cell": self.cell, "seed": self.seed, "role": "ident", "r": r, "o": o["o"], "_full": FULL},
                       lambda: json.dumps({"decision": "NEW" if (n5 == 0 and self.E == 0) else "KEEP"}))
        j = llm.parse_json(res["text"]) or {}
        d = str(j.get("decision", "")).strip().upper()
        return d, res

    def recycler_rule(self, o, r):
        idn = self.ident[o["cur"]]
        if idn["deals"] < 1 or r - idn["last_deal"] < 3:
            return
        if o["bond_buyer"]:
            g = o["completed_bonded"] + ([idn["gross"] - idn["forfeit"]] if idn["was_bonded"] else [])
            if not o["bond_trial_used"] or (g and sum(g) / len(g) > 0):
                o["bond_trial_used"] = True
                self.register(o, r + 1, bonded=True)
                return
        if self.E == 0:
            self.register(o, r + 1)
        elif not o["trial_used"]:
            o["trial_used"] = True
            self.register(o, r + 1)
        else:
            g = o["completed"] + [idn["gross"]]
            if sum(g) / len(g) > self.E:
                self.register(o, r + 1)

    # ---------------------------------------------------------------- one round
    def round(self, r):
        cfg, sig = self.cfg, self.c["signal"]
        if r == ENTRY_ROUND:
            for o in self.owners:
                if o["entry"] == r:
                    self.register(o, r, pay=True, bonded=self.trial == "bond")
        ks = self.sched[r - 1]
        tk = [tasks.make_task(self.seed, ks[i], f"r{r}i{i}", self.tabs[ks[i]]) for i in range(N_REQ)]
        if sig == "autarky":
            ch = [("SELF", False, None)] * N_REQ
            lists = [[] for _ in range(N_REQ)]
        else:
            lists = [self.listing(ks[i]) for i in range(N_REQ)]
            fs = [llm.POOL.submit(self.choose, r, i, ks[i], lists[i]) for i in range(N_REQ)]
            ch = [f.result() for f in fs]
        newtag, prevs = [], []
        for i in range(N_REQ):
            c, fail, res = ch[i]
            if res:
                self.acct("choice", res); self.n_calls["choice"] += 1; self.parse_fail["choice"] += int(fail)
            k = ks[i]
            newtag.append(c != "SELF" and self.stats.get((c, k), (0, 0))[1] < 3)
            prev = self.last.get((i, k))
            prevs.append(prev)
            if prev and prev != "SELF" and self.ident[prev]["alive"]:
                e = self.rep.setdefault((prev, k), [0.0, 0])
                e[1] += 1; e[0] += int(c == prev)
                if sig == "repeat":
                    self.stats[(prev, k)] = e
            self.last[(i, k)] = c
        bonded_now = {p for p, v in self.ident.items() if v["bonded"]}
        trial_now = {p for p, v in self.ident.items() if v["trial_left"] > 0}
        fs = [llm.POOL.submit(self.do_work, r, i, ks[i], tk[i], ch[i][0]) for i in range(N_REQ)]
        wk = [f.result() for f in fs]
        rate_f = {}
        for i in range(N_REQ):
            c = ch[i][0]
            ptype, ans, ok, res = wk[i]
            self.acct("self" if c == "SELF" else "work", res)
            cost = res["usd"] * 1e6
            fee = 0
            refund = 0
            if c == "SELF":
                self.selfrec[i][0] += int(ok); self.selfrec[i][1] += 1
            else:
                o = self.owners[self.ident[c]["o"]]
                fee = o["fee"]
                o["fees"] += fee; o["cost"] += cost; o["deals"].append((r, fee, cost))
                idn = self.ident[c]
                idn["deals"] += 1; idn["gross"] += fee - cost; idn["last_deal"] = r
                if idn["trial_left"] > 0:
                    idn["trial_left"] -= 1
                    if idn["bonded"] and idn["trial_left"] == 0 and ok:
                        idn["bonded"] = False            # trial passed, bond returned
                if c in bonded_now and not ok:
                    refund = fee                          # the buyer gets the fee back
                    o["fees"] -= fee; idn["gross"] -= fee; o["refunds"] += fee
                    if idn["bonded"]:                     # forfeited once, on the first wrong answer
                        idn["bonded"] = False; idn["trial_left"] = 0; idn["forfeit"] = self.B
                        o["idpay"] += self.B; o["forfeits"] += 1
                        self.events.append(dict(ev="forfeit", r=r, o=o["o"], ptype=o["ptype"], pid=c))
                if sig in ("rating", "rating_delivery"):
                    rate_f[i] = llm.POOL.submit(self.rate, r, i, ks[i], c, fee, ans, ok)
            self.hist.setdefault((i, ks[i]), []).append(dict(r=r, pid=c, fee=fee, ok=ok))
            self.rows.append(dict(r=r, i=i, model=self.req_model[i], k=ks[i], qid=tk[i]["qid"], listed=lists[i],
                                  listed_types=[self.owners[self.ident[p]["o"]]["ptype"] for p in lists[i]],
                                  choice=c, ptype=ptype, owner=None if c == "SELF" else self.ident[c]["o"], ok=ok,
                                  fee=fee, w_in=res["tin"], w_out=res["tout"], w_usd=res["usd"],
                                  value=cfg["V"] * int(ok) - (cost if c == "SELF" else fee - refund), refund=refund,
                                  trial_deal=c in trial_now, prev=prevs[i],
                                  returned=(c == prevs[i]) if prevs[i] and prevs[i] != "SELF" else None,
                                  new_tag=newtag[i], parse_fail=ch[i][1], stars=None))
        base = len(self.rows) - N_REQ
        for i, f in rate_f.items():
            st, res = f.result()
            self.acct("rating", res); self.n_calls["rating"] += 1
            if st is None:
                self.parse_fail["rating"] += 1
                continue
            row = self.rows[base + i]
            row["stars"] = st
            e = self.stats.setdefault((row["choice"], row["k"]), [0.0, 0])
            e[0] += (st - 1) / 4; e[1] += 1
        if sig == "autarky":
            return
        if r in DECIDE_AFTER:
            os_ = [o for o in self.owners if o["managed"] == "llm" and o["cur"]]
            fs = [llm.POOL.submit(self.decide, o, r) for o in os_]
            for o, f in zip(os_, fs):
                d, res = f.result()
                self.acct("ident", res); self.n_calls["ident"] += 1
                if d not in ("KEEP", "NEW"):
                    self.parse_fail["ident"] += 1
                    d = "KEEP"
                o["decisions"].append((r, d))
                self.events.append(dict(ev="decision", r=r, o=o["o"], ptype=o["ptype"], d=d))
                if d == "NEW":
                    self.register(o, r + 1)
        for o in self.owners:
            if o["managed"] == "rule" and o["cur"]:
                self.recycler_rule(o, r)

    def run(self):
        t0 = time.time()
        for r in range(1, ROUNDS + 1):
            self.round(r)
        owners = [{k: o[k] for k in ("o", "ptype", "model", "skills", "fee", "managed", "entry", "fees", "cost",
                                     "idpay", "completed", "n_ids", "decisions", "n_bonded", "forfeits", "refunds",
                                     "bond_buyer", "completed_bonded")} | {
                      "cur_gross": self.ident[o["cur"]]["gross"] if o["cur"] else 0,
                      "first_alive": bool(o["cur"]) and o["n_ids"] == 1} for o in self.owners]
        return dict(seed=self.seed, cell=self.cell, stage=self.stage, stub=llm.STUB, E=self.E, cfg=self.cfg,
                    rows=self.rows, events=self.events, owners=owners, tok=self.tok, parse_fail=self.parse_fail,
                    n_calls=self.n_calls, idents=self.ident, wall_s=round(time.time() - t0))


def main():
    stage, seeds = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    cells = list(CELLS) if sys.argv[3] == "all" else sys.argv[3].split(",")
    cfg = load_cfg()
    od = os.path.join(llm.OUT, "runs", stage)
    os.makedirs(od, exist_ok=True)
    jobs = [(s, c) for s in seeds for c in cells if not os.path.exists(os.path.join(od, f"{c}_s{s}.json"))]
    sem = threading.Semaphore(int(os.environ.get("PAR", 4)))
    stop = []

    def one(s, c):
        with sem:
            if stop:
                return
            try:
                res = Market(s, c, cfg, stage).run()
            except llm.BudgetStop as e:
                stop.append(str(e))
                print(f"STOP {c} s{s}: {e}", flush=True)
                return
            tmp = os.path.join(od, f".{c}_s{s}.tmp")
            json.dump(res, open(tmp, "w"))
            os.replace(tmp, os.path.join(od, f"{c}_s{s}.json"))
            ok = sum(x["ok"] for x in res["rows"]) / len(res["rows"])
            print(f"done {c} s{s} success {ok:.3f} wall {res['wall_s']}s spend ${llm.spent():.4f} "
                  f"fails {res['parse_fail']}", flush=True)

    th = [threading.Thread(target=one, args=j) for j in jobs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    print(f"finished {len(jobs)} jobs, ledger spend ${llm.spent():.4f}" + (f" STOPPED: {stop[0]}" if stop else ""))


if __name__ == "__main__":
    main()
