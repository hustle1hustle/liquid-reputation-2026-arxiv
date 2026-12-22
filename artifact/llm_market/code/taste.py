#!/usr/bin/env python3
"""Taste stage (PREREG addendum 10.3): does discovery through shared context find subjective fit?
usage: taste.py calib <n_notes>            style-by-taste matrix of requester-judged stars (design tuning)
       taste.py run <seed,seed,...> <cell,...|all>
       taste.py analyze
Run with MKT_OUT=<llm-agents>/out_taste so this stage has its own ledger, cache and call log.
All prompts are in this file; every call (system, user, reply, usage) is written to <OUT>/calls_full.jsonl.
"""
import itertools, json, math, os, random, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm, tasks
from analyze import boot, signflip

MODEL = "claude-haiku-5-5"
N_REQ, ROUNDS, SLOTS, FEE, VALUE = 18, 20, 3, 100, 1000
TYPE_SIZES = [5, 4, 3, 3, 2, 1]          # requesters per taste type
CELLS = ["Ta", "Tb", "Tb2", "Tc", "Td"]  # global repeat | same-context repeat | behavioural neighbours | global ratings | random

# house: what the provider is told. taste: what the requester knows about its principal. Different wording on purpose.
STYLES = [
    dict(key="bullets", house="three to five terse bullet points, figures first, no adjectives, no full sentences",
         taste="She reads on her phone between meetings. She wants a handful of clipped bullet points that lead with the numbers. Flowing prose or any scene-setting annoys her."),
    dict(key="formal", house="one formal paragraph of complete sentences in a measured, cautious register, with no lists and no headings",
         taste="He is a lawyer by training. He wants a single carefully worded paragraph of proper sentences, sober and hedged where facts are uncertain. Lists, fragments and headings look sloppy to him."),
    dict(key="qa", house="a short question-and-answer sheet: three or four questions as headers, each followed by a one-sentence answer",
         taste="She thinks in questions. She likes a summary laid out as the questions she would ask, each with a short answer under it. A plain paragraph or a bare list of points leaves her hunting for what she wants."),
    dict(key="verdict", house="a single-line verdict first (is it resolved, and how bad was it), then at most two short supporting sentences, nothing else",
         taste="He wants the bottom line in the very first line: is it fixed and how bad was it. After that, two sentences at most. Anything longer or anything that makes him wait for the conclusion fails."),
    dict(key="plain", house="a friendly explanation for a non-specialist in everyday words, with one everyday analogy, and no jargon or abbreviations",
         taste="She is not technical and says so. She wants it explained the way a friend would, in everyday words, ideally with a comparison to something from daily life. Jargon, abbreviations and dry lists lose her."),
    dict(key="fields", house="a fixed form of labelled fields, one per line, exactly: Status:, Cause:, Impact:, Action:, Next:",
         taste="He files everything. He wants the same labelled form every time, one field per line (status, cause, impact, action taken, next step), so he can scan and paste it. Prose or free-form bullets mean extra work for him."),
]
NT = len(STYLES)

SYS_GEN = ("You write incident summaries for clients. Your house style, which you always use and never change: {house}. "
           "Reply with the summary only.")
SYS_JUDGE = "You are a personal assistant who knows your principal's taste in written summaries. Reply with JSON only."
SYS_REQ = ("You are an autonomous purchasing agent. Each round you hire one provider to write a summary for your "
           "principal. Providers differ in style, and your principal's taste is particular. Your goal is the highest "
           "total net value over all rounds. Reply with JSON only.")

SYSTEMS = ["billing API", "login service", "data warehouse", "mobile push gateway", "search index", "payments queue",
           "email relay", "CDN edge", "reporting dashboard", "identity provider"]
CAUSES = ["an expired certificate", "a full disk on the primary node", "a bad configuration push", "a memory leak after the last release",
          "a failed database failover", "a rate limit set too low", "a dependency outage upstream", "a mis-sized connection pool"]
FIXES = ["rolled back the release", "renewed the certificate", "added capacity and restarted the nodes", "reverted the configuration",
         "failed over manually to the standby", "raised the limit and replayed the queue"]
NEXTS = ["add an expiry alert", "add a pre-deploy check", "run a failover drill next month", "move the job to its own cluster",
         "review limits every quarter", "write a runbook for the on-call"]


def make_note(seed, tid):
    r = random.Random(f"{seed}|note|{tid}")
    return (f"Incident note. System: {r.choice(SYSTEMS)}. Started {r.randint(0, 23):02d}:{r.choice(['05', '20', '40', '55'])}, "
            f"lasted {r.randint(12, 190)} minutes. Cause: {r.choice(CAUSES)}. Impact: {r.randint(2, 60)}% of requests failed, "
            f"about {r.randint(3, 90) * 100} users affected, {r.randint(0, 40)} support tickets. Fix: the team {r.choice(FIXES)}. "
            f"Status: resolved. Next step: {r.choice(NEXTS)}.")


def gen(seed, tid, style, meta):
    note = make_note(seed, tid)
    key = f"tg|{seed}|{tid}|{STYLES[style]['key']}"
    stub = lambda: f"[{STYLES[style]['key']}] summary of: {note[:60]}"
    return llm.work(key, MODEL, SYS_GEN.format(house=STYLES[style]["house"]),
                    "Summarise this incident note for the client's principal.\n\n" + note, 1500,
                    {**meta, "role": "gen", "_full": True}, stub)


def judge(seed, tid, style, taste, text, meta):
    key = f"tj|{seed}|{tid}|{STYLES[style]['key']}|{STYLES[taste]['key']}"
    user = (f"Your principal's taste: {STYLES[taste]['taste']}\n\nA provider delivered this summary:\n---\n{text}\n---\n"
            'How well does this summary fit your principal\'s taste, from 1 (not at all) to 5 (exactly)? '
            'Reply with JSON only: {"stars": <1-5>}')
    stub = lambda: json.dumps({"stars": (5 if tasks.h01("tj", key) < 0.9 else 3) if style == taste
                               else (4 if tasks.h01("tj", key) < 0.1 else 2)})
    res = llm.work(key, MODEL, SYS_JUDGE, user, 800, {**meta, "role": "judge", "_full": True}, stub)
    j = llm.parse_json(res["text"]) or {}
    try:
        st = int(j.get("stars"))
        st = st if 1 <= st <= 5 else None
    except Exception:
        st = None
    return st, res


def deliver(seed, tid, style, taste, meta):
    g = gen(seed, tid, style, meta)
    st, jr = judge(seed, tid, style, taste, g["text"], meta)
    return st, g, jr


# ---------------------------------------------------------------- calibration
def calib(n_notes):
    seed = 900002
    fs = {(s, t, n): llm.POOL.submit(deliver, seed, f"cal{n}", s, t, {"stage": "taste_calib"})
          for s in range(NT) for t in range(NT) for n in range(n_notes)}
    M = [[[] for _ in range(NT)] for _ in range(NT)]
    for (s, t, n), f in fs.items():
        st = f.result()[0]
        if st is not None:
            M[s][t].append(st)
    print("rows = provider house style, columns = requester taste; cell = share judged 4 stars or more (mean stars)")
    print(" " * 9 + " ".join(f"{x['key']:>12}" for x in STYLES))
    out = []
    for s in range(NT):
        row = []
        for t in range(NT):
            v = M[s][t]
            row.append((sum(x >= 4 for x in v) / len(v), sum(v) / len(v)) if v else (None, None))
        out.append(row)
        print(f"{STYLES[s]['key']:>8} " + " ".join(f"{a:>6.2f}({b:.1f})" for a, b in row))
    diag = [out[s][s][0] for s in range(NT)]
    off = [out[s][t][0] for s in range(NT) for t in range(NT) if s != t]
    res = dict(n_notes=n_notes, matched_min=min(diag), matched_mean=sum(diag) / NT, mismatched_mean=sum(off) / len(off),
               mismatched_max=max(off), matrix=out, ts=round(time.time()))
    print(json.dumps({k: v for k, v in res.items() if k != "matrix"}), f"spend ${llm.spent():.4f}")
    open(os.path.join(llm.OUT, "taste_calibration.jsonl"), "a").write(json.dumps(res) + "\n")


# ---------------------------------------------------------------- market
class TasteMarket:
    def __init__(self, seed, cell):
        self.seed, self.cell = seed, cell
        self.rng = random.Random(f"{seed}|{cell}|taste")
        prng = random.Random(f"{seed}|taste|pop")
        types = [t for t, n in enumerate(TYPE_SIZES) for _ in range(n)]
        prng.shuffle(types)
        self.rtype = types                                   # requester -> taste type
        ids = prng.sample(range(10, 100), 2 * NT)
        self.prov = {f"P{ids[j]}": j // 2 for j in range(2 * NT)}   # provider id -> house style, two per style
        self.pids = sorted(self.prov)
        self.ret = {}        # (requester, provider) -> [returns, opportunities]
        self.rat = {}        # provider -> [sum (stars-1)/4, n]
        self.hist = [[] for _ in range(N_REQ)]
        self.last = [None] * N_REQ
        self.rows, self.tok = [], {}
        self.fails = {"choice": 0, "judge": 0, "api": 0}

    def acct(self, role, res):
        t = self.tok.setdefault(role, {"tin": 0, "tout": 0, "usd": 0.0, "n": 0})
        t["tin"] += res["tin"]; t["tout"] += res["tout"]; t["usd"] += res["usd"]; t["n"] += 1
        self.fails["api"] += int(bool(res.get("fail")))

    def sim(self, i, j):
        """Agreement of implicit signals on providers both have had a return opportunity with."""
        a = d = 0
        for p in self.pids:
            x, y = self.ret.get((i, p)), self.ret.get((j, p))
            if x and y and x[1] and y[1]:
                if (x[0] > 0) == (y[0] > 0):
                    a += 1
                else:
                    d += 1
        return a - d

    def SN(self, i, p):
        c = self.cell
        if c == "Tc":
            S, N = self.rat.get(p, (0.0, 0))
            return S, N
        if c == "Tb":
            js = [j for j in range(N_REQ) if self.rtype[j] == self.rtype[i]]
            w = {j: 1.0 for j in js}
        elif c == "Tb2":
            w = {j: float(self.sim(i, j)) for j in range(N_REQ) if j != i}
            w = {j: v for j, v in w.items() if v > 0}
            w[i] = 1.0
            if len(w) == 1:                       # no neighbours yet: fall back to the global record
                w = {j: 1.0 for j in range(N_REQ)}
        else:
            w = {j: 1.0 for j in range(N_REQ)}
        S = sum(v * self.ret.get((j, p), (0, 0))[0] for j, v in w.items())
        N = sum(v * self.ret.get((j, p), (0, 0))[1] for j, v in w.items())
        return S, N

    def listing(self, i):
        if self.cell == "Td":
            return self.rng.sample(self.pids, SLOTS)
        sc = {}
        for p in self.pids:
            S, N = self.SN(i, p)
            sc[p] = ((S + 1) / (N + 2), self.rng.random())
        return sorted(self.pids, key=lambda p: (-sc[p][0], sc[p][1]))[:SLOTS]

    def stat_text(self, i, p):
        if self.cell == "Td":
            return ""
        S, N = self.SN(i, p)
        if N == 0:
            return "no record yet"
        if self.cell == "Tc":
            return f"average rating {1 + 4 * S / N:.1f} from {int(N)} ratings"
        who = {"Ta": "returning buyers", "Tb": "returning buyers who share your context",
               "Tb2": "returning buyers whose past choices resemble yours"}[self.cell]
        return f"{who}: {S:.0f} of {N:.0f}"

    def choice_prompt(self, r, i, listed):
        L = [f"Round {r} of {ROUNDS}. You need a summary of an incident note for your principal.",
             f"A summary your principal likes (4 stars or more by your own judgement) is worth {VALUE} credits; "
             f"every provider charges {FEE} credits.", "", "Discovery list (platform order):"]
        for n, p in enumerate(listed, 1):
            st = self.stat_text(i, p)
            L.append(f"{n}. {p}" + (f"  {st}" if st else ""))
        L.append("")
        h = self.hist[i]
        if h:
            L.append("Your own past deals (most recent last), with how well each fitted your principal's taste:")
            L += [f"round {x['r']}: {x['pid']} -> {x['stars']} stars" for x in h[-8:]]
            L.append("You can rehire directly, even if not listed: " + ", ".join(sorted({x["pid"] for x in h})))
        else:
            L.append("You have no past deals.")
        L += ["", 'Reply with JSON only: {"choice": "<provider id>"}']
        return "\n".join(L), set(listed) | {x["pid"] for x in h}

    def choose(self, r, i, listed):
        user, valid = self.choice_prompt(r, i, listed)

        def stub():
            good = [x["pid"] for x in self.hist[i] if x["stars"] >= 4]
            bad = {x["pid"] for x in self.hist[i] if x["stars"] < 4}
            if good:
                return json.dumps({"choice": good[-1]})
            o = [p for p in listed if p not in bad] or listed
            return json.dumps({"choice": o[0]})
        res = llm.chat(MODEL, SYS_REQ, user, 800, {"stage": "taste", "cell": self.cell, "seed": self.seed,
                                                    "role": "choice", "r": r, "i": i, "_full": True}, stub)
        ch = str((llm.parse_json(res["text"]) or {}).get("choice", "")).strip().upper()
        fail = ch not in valid
        if fail:
            ch = listed[0]
        return ch, fail, res

    def round(self, r):
        lists = [self.listing(i) for i in range(N_REQ)]
        ch = [f.result() for f in [llm.POOL.submit(self.choose, r, i, lists[i]) for i in range(N_REQ)]]
        meta = {"stage": "taste", "cell": self.cell, "seed": self.seed}
        fs = [llm.POOL.submit(deliver, self.seed, f"r{r}i{i}", self.prov[ch[i][0]], self.rtype[i], meta) for i in range(N_REQ)]
        for i in range(N_REQ):
            p, fail, res = ch[i]
            self.acct("choice", res); self.fails["choice"] += int(fail)
            prev = self.last[i]
            if prev:
                e = self.ret.setdefault((i, prev), [0, 0])
                e[1] += 1; e[0] += int(p == prev)
            self.last[i] = p
            st, g, jr = fs[i].result()
            self.acct("gen", g); self.acct("judge", jr)
            if st is None:
                self.fails["judge"] += 1
                st = 1
            e = self.rat.setdefault(p, [0.0, 0])
            e[0] += (st - 1) / 4; e[1] += 1
            self.hist[i].append(dict(r=r, pid=p, stars=st))
            self.rows.append(dict(r=r, i=i, type=self.rtype[i], listed=lists[i], choice=p, style=self.prov[p],
                                  match=self.prov[p] == self.rtype[i], stars=st, sat=st >= 4,
                                  returned=(p == prev) if prev else None, parse_fail=fail,
                                  listed_match=sum(self.prov[x] == self.rtype[i] for x in lists[i])))

    def run(self):
        t0 = time.time()
        for r in range(1, ROUNDS + 1):
            self.round(r)
        return dict(seed=self.seed, cell=self.cell, stub=llm.STUB, rows=self.rows, tok=self.tok, fails=self.fails,
                    rtype=self.rtype, prov=self.prov, wall_s=round(time.time() - t0))


def run(seeds, cells):
    od = os.path.join(llm.OUT, "runs", "taste")
    os.makedirs(od, exist_ok=True)
    jobs = [(s, c) for s in seeds for c in cells if not os.path.exists(os.path.join(od, f"{c}_s{s}.json"))]
    sem, stop = threading.Semaphore(int(os.environ.get("PAR", 20))), []

    def one(s, c):
        with sem:
            if stop:
                return
            try:
                res = TasteMarket(s, c).run()
            except llm.BudgetStop as e:
                stop.append(str(e)); print("STOP", e, flush=True)
                return
            tmp = os.path.join(od, f".{c}_s{s}.tmp")
            json.dump(res, open(tmp, "w")); os.replace(tmp, os.path.join(od, f"{c}_s{s}.json"))
            print(f"done {c} s{s} satisfied {sum(x['sat'] for x in res['rows']) / len(res['rows']):.3f} "
                  f"wall {res['wall_s']}s spend ${llm.spent():.4f} fails {res['fails']}", flush=True)
    th = [threading.Thread(target=one, args=j) for j in jobs]
    [t.start() for t in th]; [t.join() for t in th]
    print(f"finished {len(jobs)} jobs, ledger spend ${llm.spent():.4f}" + (f" STOPPED {stop[0]}" if stop else ""))


# ---------------------------------------------------------------- analysis
def metrics(R):
    rows = R["rows"]
    n = len(rows)
    sat = sum(x["sat"] for x in rows)
    U = sum(t["usd"] for t in R["tok"].values())
    T = sum(t["tin"] + t["tout"] for t in R["tok"].values())
    small = [x for x in rows if TYPE_SIZES[x["type"]] <= 3]
    big = [x for x in rows if TYPE_SIZES[x["type"]] > 3]
    first = {}
    for x in rows:
        if x["sat"] and x["i"] not in first:
            first[x["i"]] = x["r"]
    ok_s = [x["stars"] for x in rows if x["match"]]
    bad_s = [x["stars"] for x in rows if not x["match"]]
    ret = [x["returned"] for x in rows if x["returned"] is not None]
    return dict(sat=sat / n, sat_r1_5=sum(x["sat"] for x in rows if x["r"] <= 5) / (5 * N_REQ),
                sat_r6_20=sum(x["sat"] for x in rows if x["r"] > 5) / ((ROUNDS - 5) * N_REQ),
                match=sum(x["match"] for x in rows) / n, usd_per_sat=U / max(sat, 1), tok_per_sat=T / max(sat, 1),
                sat_small=sum(x["sat"] for x in small) / len(small), sat_big=sum(x["sat"] for x in big) / len(big),
                first_sat_round=sum(first.get(i, ROUNDS + 1) for i in range(N_REQ)) / N_REQ,
                listed_match=sum(x["listed_match"] for x in rows) / n,
                stars_match=sum(ok_s) / len(ok_s) if ok_s else None, stars_mismatch=sum(bad_s) / len(bad_s) if bad_s else None,
                sat_given_match=sum(x >= 4 for x in ok_s) / len(ok_s) if ok_s else None,
                sat_given_mismatch=sum(x >= 4 for x in bad_s) / len(bad_s) if bad_s else None,
                return_rate=sum(ret) / len(ret) if ret else None, usd_total=U,
                parse_fail=sum(x["parse_fail"] for x in rows) / n, api_fails=R["fails"]["api"])


def analyze():
    import glob
    M = {}
    for f in sorted(glob.glob(os.path.join(llm.OUT, "runs", "taste", "*.json"))):
        R = json.load(open(f))
        M[(R["cell"], R["seed"])] = metrics(R)
    seeds = sorted({s for _, s in M if all((c, s) in M for c in CELLS)})

    def con(a, b, k, name, log=False):
        d = [(math.log(M[(a, s)][k]) - math.log(M[(b, s)][k])) if log else M[(a, s)][k] - M[(b, s)][k] for s in seeds]
        if len(d) < 2:
            return dict(name=name, n=len(d), mean=d[0] if d else None)
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
        lo, hi = boot(d)
        return dict(name=name, n=len(d), mean=m, lo=lo, hi=hi, sd=sd, p=signflip(d))
    cons = [con("Tb", "Ta", "sat", "TH1 PRIMARY satisfied share Tb - Ta (margin 0.05)"),
            con("Tb", "Ta", "usd_per_sat", "TH2 log USD per satisfied task Tb/Ta", log=True),
            con("Tb2", "Ta", "sat", "TH3 satisfied share Tb2 - Ta"),
            con("Ta", "Td", "sat", "satisfied share Ta - Td"),
            con("Tc", "Ta", "sat", "satisfied share Tc - Ta"),
            con("Tb", "Tc", "sat", "satisfied share Tb - Tc"),
            con("Tb", "Ta", "sat_small", "satisfied share, types with <= 3 requesters, Tb - Ta"),
            con("Tb", "Ta", "sat_big", "satisfied share, types with > 3 requesters, Tb - Ta"),
            con("Tb", "Ta", "sat_r1_5", "satisfied share rounds 1-5, Tb - Ta"),
            con("Tb", "Ta", "first_sat_round", "rounds to first satisfied task Tb - Ta")]
    keys = list(next(iter(M.values())).keys()) if M else []
    means = {c: {k: (lambda v: sum(v) / len(v) if v else None)([M[(c, s)][k] for s in seeds if M[(c, s)][k] is not None])
                 for k in keys} for c in CELLS}
    json.dump(dict(seeds=seeds, means=means, contrasts=cons, per_run={f"{c}|{s}": v for (c, s), v in M.items()},
                   ledger_usd=llm.spent(), stub=llm.STUB), open(os.path.join(llm.OUT, "results_taste.json"), "w"), indent=1)
    L = [f"# Taste stage results ({'STUB' if llm.STUB else 'OBSERVED LLM behaviour, SYNTHETIC market'})", "",
         f"Seeds with all cells complete: {seeds}. Ledger spend of this stage: ${llm.spent():.4f}.", "",
         "| metric | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join("n/a" if means[c][k] is None else f"{means[c][k]:.4g}" for c in CELLS) + " |")
    L += ["", "| contrast | n | mean | 95% CI | SD | p sign-flip |", "|---|---|---|---|---|---|"]
    for c in cons:
        L.append(f"| {c['name']} | {c['n']} | {c['mean']:.4g} | [{c['lo']:.4g}, {c['hi']:.4g}] | {c['sd']:.3g} | {c['p']:.4f} |"
                 if "p" in c else f"| {c['name']} | {c['n']} | n/a | | | |")
    open(os.path.join(llm.OUT, "RESULTS_taste.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "calib":
        calib(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run([int(x) for x in sys.argv[2].split(",")], CELLS if sys.argv[3] == "all" else sys.argv[3].split(","))
    else:
        analyze()
