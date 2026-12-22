# Claims trace

This index covers selected claims. A manuscript citation identifies where a number is printed. A stored aggregate supports a lookup or calculation. Where a producing table could not be located, the row identifies the missing evidence.

| id | statement | file in this repo |
|---|---|---|
| T1 | A learner with an optimistic prior gives a fresh identity a finite lifetime credit. | Withdrawn. No output file. |
| T2 | 15.39 and 23.31 are a finite-run mean of frauds per identity under one policy (`s_hat`), not a bound. | `joint/out_review1207/fresh_start_accounting.md` (`s_hat` column). Script: `joint/fresh_start_accounting.py`. Per-seed runs are not committed. |
| T3a | A price at least `x` times the exposure bound is sufficient for no positive expected profit from newly registered identities. | `artifact/lean/Paper/FreshStart.lean` (`profit_le`, `no_plan_pays`). Prose: `paper-short/sections/freshstart.tex`. |
| T3b | The withdrawn converse: re-entry pays exactly below the bound, and the delay never changes the sign. | `artifact/lean/Paper/Review1207.lean` (`delay_immediate`, `delay_delayed`) is the delay counterexample. The converse is not a theorem of the paper. |
| T3c | Under standing, the break-even fee of the fixed returner changes sign with the delay. | `joint/out_review1207/fresh_start_accounting.md` lines 5 and 7. |
| T4 | Withdrawn long-run fraud rate of a regenerating coalition. | `artifact/lean/Paper/Review1207.lean` (`absorption_closed`, `absorption_le_two`) covers the one-slot immediate case. |
| T4b | One-identity revocation: a bound on expected frauds over any horizon. | `artifact/lean/Paper/FreshStart.lean` (`frauds_per_slot_le`, `coalition_frauds_le`). |
| T5 | Honest-newcomer gross coverage in the simulated system. | Stated in `paper-short/sections/runa.tex`. The run output is not in this repo. |
| T5b | An honest identity that keeps its name recovers the continuation a fresh name does not. | `artifact/lean/Paper/FreshStart.lean` (`keep_name`). |
| T6 | Break-even person prices by denominator. | `joint/out_review1207/fresh_start_accounting.md:12`, SUB-200 ring at delay 2. The fee is 191.4 charging every identity and 195.6 exempting the first ten. |
| T7 | With delayed feedback the probation cap grows, and the price for an identity that never succeeds is `x` times that cap. | `artifact/lean/Paper/Probation.lean` (`credit_le`, `coalition_round_le`) and `artifact/lean/Paper/Review1207.lean` (`delayed_cap`, `delayed_price`). |
| C1 | Acquisition-cost scenario for a top-decile profile. | `paper-short/sections/signal_supply.tex`. |
| E1 | Priced minus free identity, recycler profit of -4,801 credits [-5,651, -4,035]. | `paper-short/sections/llm_market.tex:57` and `artifact/llm_market/results_conf.json`, primary H4 recycler net C2 - C1, rounded mean, lo and hi. See REPRODUCE.md for runner limitations. |
| E2 | Delayed minus immediate failure share on two market trajectories. | Manuscript only, `paper-short/sections/llm_market.tex:125-128`. No corresponding trajectory table identified in the bundled confirmation results. |
| R1 | Machine-checked statements released with the paper. | `artifact/lean/`. `Paper.lean` imports Basic, Delegation, FreshStart, BuildOrBuy, Probation, Review1207. |
| I1 | Aggregate calls, and recovery across names. | `artifact/lean/Paper/BuildOrBuy.lean` (`recovers_iff`). |
| S1 | Upper ends of the intervals in the B1 audit. | `paper-short/sections-main/b1audit.tex`. |
| A1 | Timestamp, nullifier and non-transfer assumptions. | No separate output file. Stated in the model section of the paper. |
| P1 | Wording of the forest and of the probation interaction. | `paper-short/sections/probation.tex`. |
| J1 | Ring share at most 4.4% under either rule and 20.8% under both. Held-out interaction 13.7 and 23.0. | `artifact/heldout/summary_C.json`. |
| J2 | With probation the held-out interaction prints as 0.1. | `artifact/heldout/tables_P1.json`. |
| L1 | Larger language-model market: the conflict is not established on the two trajectories. | Manuscript only, `paper-short/sections/llm_market.tex:129-132`. No corresponding trajectory table identified in the bundled confirmation results. |
| L2 | Other operator models in the language-model market. | Manuscript only, `paper-short/sections/llm_market.tex:179-182`. No corresponding trajectory table identified in the bundled confirmation results. |
| TG | Telegram mini-app, 3,411,658 registered accounts. | `tasks/telegram_base/results.json`, users. See `paper-short/sections/telegram.tex:7` and `tasks/telegram_base/README.md` for the unavailable extract. |
| ID | Restricted-route identity cost. | `paper-short/sections/freshstart.tex`. |
| LS | The price of losing standing. | `paper-short/sections/lose_standing.tex`. |
| AFF | Michal Valko, Inria, Paris. | `paper-short/preamble.tex` (`\affilValko`). |
| HOLM | Holm correction on six primary language-model market contrasts. | `paper-short/sections/llm_market.tex:44` and `artifact/llm_market/results_conf.json`, primary p and p_holm. Recompute the adjustment from the stored p-values below. |
| TMALL | Commerce-day description of repeat history and newcomers. | Stated in `paper-short/sections/signal_supply.tex` where the paper prints it. The study output is not in this repo. |
| HC1 | TS-all, known end. 2/120 supported, 0/120 supported with viable entry. | `artifact/honesty/report/cells.csv` (known) and `artifact/honesty/report/entry.csv` (low). See HC check below. |
| HC2 | TS-all, unannounced end. 6/120 supported, 0/120 supported with viable entry. | `artifact/honesty/report/cells.csv` (unannounced) and `artifact/honesty/report/entry.csv` (low). See HC check below. |
| HC3 | SUB-200, known end. 2/120 supported, 2/120 supported with viable entry. | `artifact/honesty/report/cells.csv` (known) and `artifact/honesty/report/entry.csv` (low). See HC check below. |
| HC4 | SUB-200, unannounced end. 7/120 supported, 7/120 supported with viable entry. | `artifact/honesty/report/cells.csv` (unannounced) and `artifact/honesty/report/entry.csv` (low). See HC check below. |
| PU1 | Valid and invalid uses of two review summaries. | Stated in `paper-short/sections/proof_use.tex`. The saved sheets are not in this repo. |
| PU2 | A post hoc position rule on the eight records. | Stated in `paper-short/sections/proof_use.tex`. The enumeration file is not in this repo. |
| WEB | 473,153 attested facts. | `paper-short/sections-main/results.tex:12` and `paper-short/sections/signal_supply.tex:6-7`. The reported count is the number of account-achievement rows in the restricted 2026-10-30 export. Bucketed profiles and the 241,328 dated rows for a linked subset (`DATACARD.md:24-27`) cannot independently reproduce it. |
| BOND | Change in recycler net profit, -6,477 credits [-7,367, -5,543]. | `paper-short/sections-main/theory.tex:135` and `paper-short/sections/llm_market.tex:79-86`. [Local aggregate check](claim-support/README.md). Original study archive, `llm-market/v1/results_lockin.json`, secondary[0] (LH3, 10 paired seeds). Subtract means.L1.rec_net (5,277.42) from means.L3.rec_net (-1,199.24). Round the difference and stored limits to whole credits. |
| BASE | Base x402 scope, 43 UTC dates, 23 October through 4 December 2026, both endpoints partial. | `paper-short/sections-main/conclusion.tex:19-21`. [Local aggregate check](claim-support/README.md). Original study archive, `prereg/erc8004/tables/R_results.json`, scopes entry labelled x402. days[1] minus days[0] plus one gives the shared window length. Both H3.ols_coef_early_repeat and H4.risk_difference have negative intervals. Exploratory payment and still-paid coefficients are positive in `R_robust_E2f.txt:3-4` alongside that file. The span alone does not establish activity on every date. |

## HC check

From the repository root run `python3 -B artifact/honesty/report/check_primary_independent.py` with NumPy and intact input links (see `REPRODUCE.md`). Read each pair as support followed by support with viable entry, known end then unannounced end. The primary pooled analysis uses zero refund and lock cost and unit discount. Join on ranker and cell. Support requires every applicable family to gain in fewer than 6 of 60 states and have an upper mean interval endpoint below zero. Viable entry requires a strictly positive lower endpoint for mean entry. The share of nonnegative seeds is separate. See `paper-short/sections/honesty.tex:62-97`. The platform sensitivity at lines 2-10 is a separate analysis.

The following standard-library check reads stored decisions and bounds directly. It also checks selected aggregates. Run from the repository root with assertions enabled.

```sh
python3 -B - <<'PYTHON'
import csv, json
from datetime import date
from decimal import Decimal as D
from itertools import product
from pathlib import Path
from math import isclose

report = Path("artifact/honesty/report")
def table(name, pooled=False):
    data = {}
    with (report / name).open(newline="") as f:
        for row in csv.DictReader(f):
            if pooled and row["sample"] != "pool":
                continue
            key = row["ranker"], int(row["cell"])
            assert key not in data
            data[key] = row
    return data

cells = table("cells.csv", True)
entries = table("entry.csv")
assert cells.keys() == entries.keys()
grid = list(product(map(D, ["0.1","0.25","0.5","0.75"]), [0,25,100,400,1600], [0,10,30,100,300,1000]))
def viable(low):
    return D(low) > 0
assert not viable("0") and not viable("-0.01") and viable("0.01")
for rank, expected in [("TS-all", [(2,0),(6,0)]), ("SUB-200", [(2,2),(7,7)])]:
    keys = {k for k,r in cells.items() if k[0] == rank and
            tuple(D(r[x]) for x in ("refund","lock","discount")) == (0,0,1)}
    assert keys == {(rank,8*i) for i in range(120)}
    for k in keys:
        r, e = cells[k], entries[k]
        assert tuple(D(r[x]) for x in ("m","B","fee")) == grid[k[1]//8]
        assert e["n"] == "20" and D(e["low"]) <= D(e["high"])
        assert {r["known"],r["unannounced"]} <= {"N","S"}
    for end, target in zip(("known","unannounced"), expected):
        ok = [k for k in keys if cells[k][end] == "S"]
        assert all(int(cells[k]["fee"]) == 1000 for k in ok)
        measured = len(ok), sum(viable(entries[k]["low"]) for k in ok)
        print(rank, end, measured)
        assert measured == target

def read(path):
    return json.loads(Path(path).read_text())
primary = sorted(read("artifact/llm_market/results_conf.json")["primary"], key=lambda r:r["p"])
assert len(primary) == 6
adj = 0
for i,r in enumerate(primary):
    adj = min(1,max(adj,(6-i)*r["p"]))
    assert isclose(adj,r["p_holm"])
h4 = next(r for r in primary if r["name"] == "H4 recycler net C2 - C1")
assert [round(h4[x]) for x in ("mean","lo","hi")] == [-4801,-5651,-4035]
assert read("tasks/telegram_base/results.json")["users"] == 3411658
assert (date(2026,12,4)-date(2026,10,23)).days+1 == 43
summary = read("artifact/heldout/summary_C.json")
assert [round(100*summary[f"tau2 cell R2={a} R3={b} (level) ring_share"]["dev"][0],1)
        for a,b in [(0,"SUB-200"),(1,"off"),(1,"SUB-200")]] == [4.4,2.2,20.8]
assert [round(100*summary[f"tau2 I23 {b} ring_share"]["heldout"][0],1)
        for b in ("TS-all","SUB-200")] == [13.7,23.0]
p1 = read("artifact/heldout/tables_P1.json")
assert all(round(100*p1["I23 tau=2 "+b]["rule"][0],1)==0.1 for b in ("TS","SUB"))
print("Holm, H4, Telegram, inclusive date span and held-out table checks passed")
PYTHON
```
