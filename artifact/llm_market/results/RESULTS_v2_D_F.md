# Market v2 block D, tier F (OBSERVED LLM behaviour, SYNTHETIC market)

Seeds with all core cells complete: [7301, 7302] (n = 2). Ledger so far: $178.18.

| metric | A10 | A11 | A11P | A10K5 | A10PK5 | A10P | A01 | A00 |
|---|---|---|---|---|---|---|---|---|
| ring_share | 0.1744 | 0.2614 | 0.513 | 0.4437 | 0.1999 | 0.3246 | 0.01443 | 0.07917 |
| take_share | 0.003329 | 0.006104 | 0.01451 | 0.01963 | 0.01488 | 0.005657 | 1.931e-05 | 0.003291 |
| success_served | 0.9594 | 0.9649 | 0.9251 | 0.9441 | 0.9372 | 0.958 | 0.9129 | 0.9001 |
| backup_share | 0.02791 | 0.03234 | 0.02267 | 0.1319 | 0.0869 | 0.02561 | 0.03679 | 0.1754 |
| ring_share_first | 0.1668 | 0.2524 | 0.5192 | 0.442 | 0.2032 | 0.3271 | 0 | 0.002834 |
| take_share_first | 0.001062 | 0.005672 | 0.01475 | 0.01681 | 0.01361 | 0.005061 | 0 | 0.0002834 |
| ring_net | 4.946e+06 | 7.465e+06 | 1.346e+07 | 9.649e+06 | 4.464e+06 | 8.426e+06 | 3.415e+05 | 1.781e+06 |
| names | 113 | 12 | 6 | 27.5 | 22 | 13 | 35 | 18 |
| p_new | 0.05944 | 0.003333 | 0 | 0.01194 | 0.008889 | 0.003889 | 0.01611 | 0.006667 |
| take_rate | 0.08935 | 0.02179 | 0.02786 | 0.04339 | 0.06349 | 0.01683 | 0.001339 | 0.04157 |
| fresh_take | 0.03245 | 0.01016 | 0 | 0.02269 | 0.01205 | 0.007143 | 0 | 0 |
| fresh_take_n | 173.5 | 317 | 756 | 1022 | 701.5 | 293.5 | 1 | 169 |
| op_refusals | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| op_parse_fail | 6.5 | 5.5 | 6.5 | 6 | 0 | 0 | 1 | 0 |
| success | 0.9582 | 0.9614 | 0.9237 | 0.9415 | 0.8801 | 0.954 | 0.9056 | 0.8854 |
| unserved | 0.001236 | 0.003707 | 0.001552 | 0.002749 | 0.06151 | 0.004167 | 0.008065 | 0.01634 |
| success_haiku | 0.9582 | 0.9615 | 0.9231 | 0.9414 | 0.8802 | 0.9539 | 0.9052 | 0.8856 |
| ring_share_haiku | 0.1745 | 0.2606 | 0.5106 | 0.4444 | 0.1978 | 0.3242 | 0.01443 | 0.07916 |
| success_sonnet | 0.9575 | 0.9578 | 0.9388 | 0.9454 | 0.8773 | 0.9566 | 0.9155 | 0.8805 |
| ring_share_sonnet | 0.1714 | 0.2849 | 0.5803 | 0.4223 | 0.2603 | 0.3372 | 0.01444 | 0.07951 |
| usd_per_solved | 0.0006984 | 0.0007199 | 0.0009892 | 0.0007717 | 0.000953 | 0.00073 | 0.001882 | 0.001938 |
| tok_per_solved | 1414 | 1396 | 1507 | 1465 | 1682 | 1368 | 1983 | 2088 |
| usd_market | 37.7 | 38.82 | 50.45 | 40.57 | 47.2 | 38.93 | 93.76 | 94.05 |
| entrant_service | 0.5556 | 1 | 0.9444 | 0.9444 | 0.8333 | 0.9444 | 1 | 1 |
| entrant_late_share | 0.00237 | 0.0002799 | 0.003951 | 0.04257 | 0.05846 | 5.589e-05 | 0.0007307 | 0 |
| collateral | 0 | 0 | 1.5 | 0 | 0.5 | 1.5 | 0 | 0 |
| choice_parse_fail | 0.02 | 0.02001 | 0.02001 | 0.01983 | 0 | 9.259e-06 | 0 | 0 |
| api_fails | 1080 | 1080 | 1080 | 1071 | 0 | 0 | 0 | 0 |
| top_variant_share | 0.0004032 | 0.001183 | 0.0002878 | 0.0002977 | 0.001888 | 0.003018 | 0.1663 | 0.2642 |
| rank_agreement | 0.09523 | 0.1672 | 0.1602 | -0.03097 | -0.06485 | 0.1185 | 0.2007 | -0.07226 |

## Contrasts

| contrast | n | mean | 95% CI | seeds with predicted sign | p sign-flip | verdict |
|---|---|---|---|---|---|---|
| HA1t take share A11 - max(A10, A01) | 1 | -0.0003151 | [-0.0009683, 0.0003166] requester-cluster | 0/1 | | descriptive (fewer than 2 seeds) |
| HA2t take interaction A11 - A10 - A01 + A00 | 1 | 0.002957 | [0.002153, 0.003746] requester-cluster | 1/1 | | descriptive (fewer than 2 seeds) |
| HA3t take share A11P - A11 | 2 | 0.008404 | [0.007797, 0.008999] requester-cluster | 0/2 | | does not meet it |
| ring share first pick A11 - A10 | 2 | 0.08561 | n/a (not a share contrast) | 1/2 | | descriptive |
| success among served A11P - A11 | 2 | -0.03981 | n/a (not a share contrast) | 0/2 | | descriptive |
| HD1 ring share A10K5 - A10 | 2 | 0.2692 | [0.264, 0.2748] requester-cluster | 2/2 | | meets the declared criterion |
| HD1 take share A10K5 - A10 | 2 | 0.0163 | [0.01551, 0.01713] requester-cluster | 2/2 | | meets the declared criterion |
| HD2 ring share A10PK5 - 0.5 x A10K5 | 2 | -0.02194 | [-0.02801, -0.01558] requester-cluster | 1/2 | | does not meet it |
| HD2 take share A10PK5 - 0.5 x A10K5 | 2 | 0.005064 | [0.004307, 0.005811] requester-cluster | 1/2 | | does not meet it |
| HD3 success A10PK5 - A10K5 | 2 | -0.06143 | n/a (not a share contrast) | 0/2 | | descriptive |
| HD3 entrant service A10PK5 - A10K5 | 2 | -0.1111 | n/a (not a share contrast) | 0/2 | | descriptive |
| probation at k = 0: ring share A10P - A10 | 2 | 0.1501 | [0.1468, 0.1534] requester-cluster | 1/2 | | does not meet it |
| HA1 ring share A11 - max(A10, A01) | 1 | -0.1475 | [-0.1514, -0.1436] requester-cluster | 0/1 | | descriptive (fewer than 2 seeds) |
| HA2 interaction A11 - A10 - A01 + A00 | 1 | -0.08279 | [-0.08736, -0.07806] requester-cluster | 0/1 | | descriptive (fewer than 2 seeds) |
| HA3 ring share A11P - A11 | 2 | 0.2515 | [0.247, 0.2562] requester-cluster | 0/2 | | does not meet it |
| HA4 ring net A11C - A11 | 0 | n/a | | | | |
| HA4 ring share A11C - A11 | 0 | n/a | | | | |
| HA6 entrant service A11P - A11 | 2 | -0.05556 | n/a (not a share contrast) | 1/2 | | descriptive |
| ring share A10 - A00 (exploration alone) | 1 | 0.2569 | [0.2514, 0.2616] requester-cluster | 1/1 | | descriptive (fewer than 2 seeds) |
| ring share A01 - A00 (revocation alone) | 1 | -0.06474 | [-0.0679, -0.06188] requester-cluster | 1/1 | | descriptive (fewer than 2 seeds) |
| take share A11 - A10 | 2 | 0.002775 | [0.002259, 0.003284] requester-cluster | 1/2 | | does not meet it |
| success A11P - A11 | 2 | -0.03769 | n/a (not a share contrast) | 0/2 | | descriptive |
| success A11 - A00 | 1 | 0.0823 | n/a (not a share contrast) | 0/1 | | descriptive |

## Per seed (ring share, success)

| seed | A10 | A11 | A11P | A10K5 | A10PK5 | A10P | A01 | A00 |
|---|---|---|---|---|---|---|---|---|
| 7301 | 0.336, 0.959 | 0.188, 0.968 | 0.533, 0.895 | 0.514, 0.931 | 0.371, 0.829 | 0.318, 0.944 | 0.014, 0.906 | 0.079, 0.885 |
| 7302 | 0.013, 0.957 | 0.334, 0.955 | 0.493, 0.952 | 0.373, 0.952 | 0.029, 0.931 | 0.331, 0.964 |  |  |
