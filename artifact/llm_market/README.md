# Markets of language-model agents (paper, Appendices D.10 and D.11)

Synthetic markets, no human participants. Every row is a decision of a language-model agent or of a scripted provider.

| path | what |
|---|---|
| `check_runs.py` | unpacks the raw runs, reruns the analysis and compares with the stored results and Tables 37 and 38. No key or network needed. |
| `runs/*.tar.xz` | raw runs, one JSON per market: every purchase, provider identity and operator decision. `out` small market (pilot, confirmatory), `out_taste` taste stage, `out_lockin` bonded slot, `out_v2d` blocks D and E, `out_v2` block N. `out_v2/runs/A` holds two markets lost to a spending limit. The paper does not use them. |
| `code/` | market runners with the prompts (`market.py`, `taste.py`, `market2.py`), tasks, model client, analysis |
| `results_conf.json`, `results/` | stored result files behind the tables |
| `SPEND.md`, `spend.json`, `verify_spend.py` | list-price spend |

Not included: the text of every model reply (about 1.7 GB), the itemized spend ledger and the frozen plans. New markets need
a model key: set `LLM_KEY_PATH` and `LLM_BACKEND`. `LLM_STUB=1` runs the first market without a model.
