# Tier ladder (one ladder, used by every task)

Source: `graphs/synthetic/meta.json` `ladders` (cents in the file, USD here). Travel and AI spend
share one ladder. A claim at tier t proves spend of at least the floor of t.

| tier | provable floor (travel, AI) | spend_floor_usd used in the manipulation-cost task (B2) | mobility floor | gaming floor |
|---|---|---|---|---|
| 0 | no claim | $0 | no claim | no claim |
| 1 | $0 (any verified non-zero spend) | $50, stylised | 0 trips | 0 hours |
| 2 | $1,000 | $1,000 | 50 trips | 100 hours |
| 3 | $5,000 | $5,000 | 500 trips | 1,000 hours |
| 4 | $25,000 | $25,000 | 2,000 trips | 5,000 hours |
| 5 | $100,000 | $100,000 | not defined | not defined |

- `spend_floor_usd`: lower bound on outlay, not net cost; value consumed and resale are not subtracted.
- The $50 for tier 1 is a stylised price ("one real account with one real payment"), because the
  provable floor of tier 1 is $0. It is a modelling choice, not a measured cost.
- `floor_weighted` (tasks/manipulation_cost/, B2) mints teleport mass equal to the provable floor, so a tier-1 claim mints $0.
- Tier 5 exists in the ladder but no node in rep-synth v0.1.0 holds it (travel tiers reach 4, AI,
  mobility and gaming reach 3).
- Code: `rep_graphs.experiment.ladder_usd` and `spend_floor_usd`.
