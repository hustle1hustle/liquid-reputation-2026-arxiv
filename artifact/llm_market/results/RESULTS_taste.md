# Taste stage results (OBSERVED LLM behaviour, SYNTHETIC market)

Seeds with all cells complete: [5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008, 5009, 5010, 5011, 5012, 5013, 5014, 5015, 5016]. Ledger spend of this stage: $4.5469.

| metric | Ta | Tb | Tb2 | Tc | Td |
|---|---|---|---|---|---|
| sat | 0.6788 | 0.8767 | 0.7741 | 0.6573 | 0.8134 |
| sat_r1_5 | 0.4368 | 0.6021 | 0.4681 | 0.4632 | 0.4861 |
| sat_r6_20 | 0.7595 | 0.9683 | 0.8762 | 0.722 | 0.9225 |
| match | 0.6094 | 0.8434 | 0.6939 | 0.5656 | 0.7569 |
| usd_per_sat | 0.0004223 | 0.0003089 | 0.0003695 | 0.0004514 | 0.0003366 |
| tok_per_sat | 1934 | 1447 | 1706 | 2044 | 1543 |
| sat_small | 0.616 | 0.8642 | 0.7358 | 0.5938 | 0.8146 |
| sat_big | 0.7417 | 0.8892 | 0.8125 | 0.7208 | 0.8122 |
| first_sat_round | 6.712 | 2.92 | 4.757 | 6.868 | 3.882 |
| listed_match | 0.5564 | 1.356 | 0.8691 | 0.5389 | 0.4939 |
| stars_match | 4.367 | 4.383 | 4.399 | 4.41 | 4.39 |
| stars_mismatch | 2.095 | 2.274 | 2.417 | 2.199 | 2.385 |
| sat_given_match | 0.9843 | 0.9831 | 0.9834 | 0.9859 | 0.9825 |
| sat_given_mismatch | 0.193 | 0.2428 | 0.2907 | 0.2272 | 0.2728 |
| return_rate | 0.724 | 0.8876 | 0.805 | 0.7136 | 0.837 |
| usd_total | 0.1013 | 0.09743 | 0.1025 | 0.1036 | 0.09812 |
| parse_fail | 0 | 0 | 0 | 0.0001736 | 0 |
| api_fails | 0 | 0 | 0 | 0 | 0 |

| contrast | n | mean | 95% CI | SD | p sign-flip |
|---|---|---|---|---|---|
| TH1 PRIMARY satisfied share Tb - Ta (margin 0.05) | 16 | 0.1979 | [0.1559, 0.2375] | 0.0862 | 0.0000 |
| TH2 log USD per satisfied task Tb/Ta | 16 | -0.3017 | [-0.375, -0.225] | 0.16 | 0.0001 |
| TH3 satisfied share Tb2 - Ta | 16 | 0.09531 | [0.05, 0.1398] | 0.097 | 0.0023 |
| satisfied share Ta - Td | 16 | -0.1345 | [-0.1858, -0.08247] | 0.11 | 0.0005 |
| satisfied share Tc - Ta | 16 | -0.02153 | [-0.07569, 0.03212] | 0.117 | 0.4744 |
| satisfied share Tb - Tc | 16 | 0.2194 | [0.1663, 0.272] | 0.112 | 0.0000 |
| satisfied share, types with <= 3 requesters, Tb - Ta | 16 | 0.2483 | [0.1698, 0.3281] | 0.166 | 0.0000 |
| satisfied share, types with > 3 requesters, Tb - Ta | 16 | 0.1476 | [0.07465, 0.2344] | 0.167 | 0.0000 |
| satisfied share rounds 1-5, Tb - Ta | 16 | 0.1653 | [0.1299, 0.1979] | 0.0726 | 0.0001 |
| rounds to first satisfied task Tb - Ta | 16 | -3.792 | [-4.58, -3] | 1.67 | 0.0000 |
