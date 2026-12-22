# Telegram launch base (ONGOING)

The paper describes this launch base in the [Telegram appendix](../../paper-short/sections/telegram.tex). This folder contains an aggregate summary and plans for further studies. The node table has been absent from this repository since 5 December 2026.

## The base

3,411,658 registered accounts in the REP Telegram mini-app, one row per account, node attributes as of 2025-10-09, all as coarse buckets and flags. The operator reports no overlap with REP Web. The identifiers are keyed separately and the paper does not join the cohorts. Loader: `rep_graphs.load_telegram()`; columns: [`graphs/telegram/schema.json`](../../graphs/telegram/schema.json).

## Summary

Computed by [`summary_stats.py`](summary_stats.py) into [`results.json`](results.json). Aggregates only; every cell covers at least 5 users, and values suppressed at source (k >= 5 on the attribute tuple) make up at most 0.07% of any column.

| attribute | distribution (share of users) |
|---|---|
| platform rank (1 highest) | 1: 0.5%, 2: 1.5%, 3: 3.0%, 4: 10%, 5: 20%, 6: 30%, 7: 35% |
| REP percentile | p00-50: 50.0%, p50-80: 30.2%, p80-95: 14.7%, p95-99: 4.0%, p99-100: 1.0% |
| attested facts | 0: 32.3%, 1-4: 54.4%, 5-9: 11.7%, 10-19: 1.5%, 20+: 0.04% (1,525 users) |
| Telegram Stars payment | 3.0% (101,138 users) |
| gift value tier | 0: 99.2%, 1: 1,496 users, 2: 23,550, 3: 990, 4+: 1,742 |
| NFT or jetton fact | 12.8% (435,602) |
| TON DeFi fact | 2.9% (98,587) |
| soulbound-token fact | 7.3% (249,598) |
| TON wallet linked | 40.8% (1,393,598) |
| users invited | 0: 99.0%, 1: 16,172 users, 2-4: 10,596, 5-9: 2,672, 10-49: 1,468, 50+: 109 |
| acquisition campaign | 12 campaigns; the largest holds 89.9% of users; 288,627 users have none and 15,399 several |
| blacklisted wallet | 3,411,634 users unflagged in this copy; the label for flagged wallets is requested for study (a) |

## Planned studies

| study | question | data |
|---|---|---|
| (a) Costly facts against the platform blacklist | Do costly facts (Stars payments, gifts, DeFi, held assets) separate blacklisted wallets better than cheap ones? This gives Q1 a label at 3.4M scale. | The blacklist label and its definition are being confirmed with the platform, so that the label is independent of the facts it is tested against. |
| (b) Batch-farm detection | Do acquisition campaigns and invite fanout identify batch-farmed accounts, as the composition test does on REP Web? | This copy: `acq_source`, `invite_fanout`. |
| (c) The invite tree at 3.4M scale | With child, parent and invite week for every user, rerun Q1, Q3 and the spectral problem of Section 9 at about 100 times the size of REP Web. | Requested from the platform. |
