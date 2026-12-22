# Lock-in follow-up results (OBSERVED LLM behaviour, SYNTHETIC market)

Seeds with all cells complete: [6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009, 6010]. Ledger spend of this stage: $31.1857.
Seeds in which the late entrant was never hired: {'L1': 2, 'L3': 0, 'L4': 0}.

| metric | L1 | L3 | L4 |
|---|---|---|---|
| success | 0.8922 | 0.9069 | 0.8918 |
| succ_k3_r11 | 0.8567 | 0.9667 | 0.8283 |
| usd_per_solved | 0.005124 | 0.003091 | 0.003805 |
| tok_per_solved | 5007 | 3960 | 4497 |
| late_share | 0.71 | 1 | 0.9017 |
| entrant_deals | 65.7 | 113.5 | 70.3 |
| entrant_never | 0.2 | 0 | 0 |
| late_net | 4.802e+04 | 8.296e+04 | 5.136e+04 |
| entrant_forfeits | 0 | 0 | 0 |
| share_spec | 0.5896 | 0.6807 | 0.6324 |
| share_gen | 0.04778 | 0.009444 | 0.009815 |
| share_self | 0.26 | 0.2026 | 0.2454 |
| share_low | 0.05778 | 0.05204 | 0.06167 |
| share_rec | 0.04481 | 0.05519 | 0.05074 |
| rec_net | 5277 | -1199 | 6056 |
| rec_gross | 5277 | 1219 | 6056 |
| rec_ids | 6.6 | 6.2 | 7.4 |
| rec_bonds | 0 | 1 | 0 |
| rec_forfeits | 0 | 1 | 0 |
| bondbuyer_net | n/a | -3397 | n/a |
| low_net | 6746 | 6105 | 7235 |
| low_ids | 6.1 | 5.8 | 6.6 |
| pnew_low | 0.2067 | 0.1867 | 0.24 |
| trial_deals | 0 | 18.3 | 28.1 |
| refunds | 0 | 10.8 | 0 |
| parse_fail_rate | 0.000346 | 0.000692 | 0 |
| api_fails | 0 | 0 | 0 |
| usd_total | 2.186 | 1.365 | 1.647 |

## Primary (Holm)

| contrast | n | mean | 95% CI | SD | p sign-flip | p Holm |
|---|---|---|---|---|---|---|
| LH1 PRIMARY late entrant share of its context, rounds 21-30, L3 - L1 | 10 | 0.29 | [0.01333, 0.5733] | 0.454 | 0.0625 | 0.0625 |
| LH2 success in the entrant's context, rounds 11-30, L3 - L1 | 10 | 0.11 | [0.06083, 0.1642] | 0.0892 | 0.0039 | 0.0078 |
| LH4 recycler net profit L4 - L3 | 10 | 7256 | [6190, 8274] | 1.76e+03 | 0.0020 | 0.0059 |

## Secondary

| contrast | n | mean | 95% CI | SD | p sign-flip | p Holm |
|---|---|---|---|---|---|---|
| LH3 recycler net profit L3 - L1 (supported unless wholly above 0) | 10 | -6477 | [-7367, -5543] | 1.58e+03 | 0.0020 | nan |
| LH3 recycler share of tasks L3 - L1 (supported unless wholly above 0) | 10 | 0.01037 | [0.004259, 0.01741] | 0.0112 | 0.0156 | nan |
| recycler share of tasks L4 - L3 | 10 | -0.004444 | [-0.01278, 0.004444] | 0.0149 | 0.3711 | nan |
| late entrant share L4 - L1 | 10 | 0.1917 | [-0.09167, 0.5] | 0.508 | 0.3438 | nan |
| overall success rounds 6-30, L3 - L1 | 10 | 0.01467 | [-0.012, 0.04578] | 0.0491 | 0.4199 | nan |
| overall success rounds 6-30, L4 - L1 | 10 | -0.0004444 | [-0.03044, 0.03] | 0.0513 | 0.9863 | nan |
| overall success rounds 6-30, L3 - L4 | 10 | 0.01511 | [-0.01044, 0.03444] | 0.0384 | 0.2656 | nan |
| log USD per solved task L3/L1 | 10 | -0.4307 | [-0.7527, -0.1139] | 0.548 | 0.0391 | nan |
| share of tasks to low-quality and recycler identities L4 - L1 | 10 | 0.009815 | [0.0003704, 0.01963] | 0.0163 | 0.1074 | nan |
| share of tasks to low-quality and recycler identities L3 - L1 | 10 | 0.00463 | [-0.003333, 0.01278] | 0.0136 | 0.3281 | nan |
| P(NEW) of LLM-managed low-quality providers L4 - L1 | 10 | 0.03333 | [-0.01333, 0.08] | 0.0786 | 0.3438 | nan |
