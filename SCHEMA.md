# SCHEMA

Node and edge types of the graph in this release, plus the planned real-derived graphs. Loader: the
`rep_graphs` package. Datasheet: [DATACARD.md](DATACARD.md). Privacy method for any
real-derived release: [PRIVACY.md](PRIVACY.md).

| graph | status | where | loader |
|---|---|---|---|
| rep-synth v0.1.0 | SYNTHETIC, in this release | `graphs/synthetic/` | `load_synthetic()` |
| REP Web, pseudonymized | real-derived, not in this repo; available under a data use agreement | not in this repo | `load_rep_web()` (needs the agreement files) |
| Telegram launch base, pseudonymized (node attributes) | real-derived, not in this repository since 5 December 2026; schema in `graphs/telegram/schema.json` | `graphs/telegram/` | `load_telegram()` (raises without the file) |
| Farcaster invite sample; X and Telegram-TON graphs | real-derived, not distributed / planned | | `load_farcaster()` (raises) |

Conventions: all files are parquet. Any real-derived graph is pseudonymized (re-keyed ids,
bucketed attributes): ids are truncated keyed-hash pseudonyms, never raw ids. Pseudonymization
protects identifiers, not structure; see [PRIVACY.md](PRIVACY.md). `suppressed` means a value
removed by the k >= 5 step. Directed edges are stated as `src -> dst`.

---

## 1. Synthetic graph (rep-synth v0.1.0)

10,000 users, 18,992 edges, seed `0x524550000001`. Counts and version: `graphs/synthetic/meta.json`.

### Node type `user` (`nodes.parquet`)

| column | type | meaning |
|---|---|---|
| `node_id` | int | 0..9999, the generator index (id `s{i:05d}` in `artifact/graph/`) |
| `join_order` | int | generation order; an invite parent always has a smaller value. Use as time. |
| `latent_archetype` | str | hidden generator type: power-user, builder, nomad, music-head, luxury, student, normie. **Evaluation ground truth only.** |
| `city` | str | one of 20 cities |
| `travel_tier`, `ai_tier`, `mobility_tier`, `gaming_tier` | int 0..4 | **attested** contexts (synthetic playground): 0 = no claim, 1..4 = tier on the ladder below. |
| `verified_mass` | int | sum of the four tiers |
| `max_verified_tier` | int | max of the four tiers |
| `github_band` ... `luma_band` (7) | int 0..4 | **self-declared** bands (github, linkedin, strava, chess, duolingo, amazon, luma). Claimed, not attested. |
| `taste_<scene>` (8) | int 0..9 | taste vector over electronic, experimental, hyperpop, rap, classical, rock, ambient, pop |
| `invite_parent` | int | inviter's `node_id`, -1 for roots |
| `synthetic` | bool | Legacy benchmark membership. Always true, including node 0. Graph structure, edges and room memberships are simulated. |
| `profile_origin` | str | Present only in regenerated `nodes.parquet`. For the shipped table, use `legacy-provenance.json`. The value is `synthetic` for all 10,000 users, including node 0. Exclude from features and labels. |

The seeded simulation generated every profile, including the city and numeric sample values.
It used no personal profile as input.
The rep-synth data files are licensed under [CC BY 4.0](LICENSE-DATA).
Profile origin does not establish field-level verification.
The additive provenance revision of v0.1.0 appends `profile_origin` to the user table.
In the shipped `legacy-provenance.json` and in regenerated `meta.json`, `provenance.graph` is `simulated`, `provenance.profile_column` is `profile_origin`,
and `provenance.author_based_node_ids` is `[]`. The counts in `provenance.profiles` are
`author_based = 0` and `synthetic = 10000`.
For a legacy v0.1.0 table missing the column, verify the release and the complete unique ID
range 0..9999 before applying the same mapping by ID. Row order is irrelevant.
Other exports require their own provenance review.

### Tier ladder (the one ladder used everywhere)

| context | t1 | t2 | t3 | t4 |
|---|---|---|---|---|
| travel spend (USD) | $0 | $1,000 | $5,000 | $25,000 |
| AI spend (USD) | $0 | $1,000 | $5,000 | $25,000 |
| mobility (trips) | 0 | 50 | 500 | 2,000 |
| gaming (hours) | 0 | 100 | 1,000 | 5,000 |

Values are floors: a tier-N claim proves at least the t_N value. A tier-1 claim proves only that
an attested account exists, so its floor is $0; Q1 prices acquiring one at a stylised $50. In
`meta.json` the `ladders.<context>.floors` array lists t1, t2, t3, t4 in that order (cents for
money); its fifth entry is unused.

### Edge types (`edges.parquet`: `src, dst, type, weight, giver_band, synthetic`)

| type | direction | meaning |
|---|---|---|
| `invite` | inviter -> invitee | invite tree |
| `endorse` | giver -> receiver | a social edge. `giver_band` = giver's max attested tier (`max_verified_tier`) at creation. Edges pass weight between people, they do not create it. |

Per-type counts: `graphs/synthetic/meta.json`.

### Bipartite `member` (`room_membership.parquet`: `node_id, room_id, synthetic`)

User -> chat-room memberships over 140 rooms (0..2 rooms per user). Room assignment is
archetype-biased. `load_synthetic(with_rooms=True)` adds `room:<id>` nodes and `member` edges.

---

## 2. REP Web and Telegram, pseudonymized (real-derived)

The REP Web files are not in this repo. Column names used by the loader are `rep_graphs.REP_WEB_COLS`.
The Telegram schema is `graphs/telegram/schema.json`. The Farcaster sample is not distributed: its structure re-identifies
against public pages (measured in [PRIVACY.md](PRIVACY.md)), and `load_farcaster()` raises.

---

## 3. Planned exports: REP Web, X, Telegram-TON, Farcaster

Planned, not in this release. The summary below lists the types only. Every amount or count is a
bucket label, every id a keyed-hash pseudonym, and every table passes k >= 5 on its
quasi-identifier tuple. That is not enough for a graph: whether any version can leave our
infrastructure is decided by the structural attack in [PRIVACY.md](PRIVACY.md).

| entry point | node types | edge types |
|---|---|---|
| **REP Web** (EVM wallet surface) | `user` (join week, rank / percentile, tier, attested facts, verticals, invite depth and fan-out), `wallet`, `chain`, `protocol`, `achievement`, `x_account` | `invited_by` (child -> parent), `owns_wallet`, `active_on_chain`, `used_protocol`, `has_achievement`, `linked_x` |
| **X** | `x_account` (account age, follower / tweet buckets, premium, Moniscore-style signal percentiles: smart / VC / influencer followers, smart mentions, graph power) | `follows`, `engages` (aggregated per pair, type, week; no content) |
| **Telegram-TON** | `tg_user` (tier, paid subscription, attested asset, gifts value bucket, premium username, TON domain), `ton_wallet`, `tg_achievement`, `tg_gift_class` | `tg_invited_by`, `tg_same_group`, `tg_holds_gift_class`, `tg_owns_wallet`, `tg_has_achievement`, `ton_holds_asset`, `ton_used_protocol` |
| **Farcaster** | `fc_user` (score percentile, achievements, follower buckets, verified addresses), `fc_achievement` | `fc_invited_by`, `fc_follows`, `fc_has_achievement`, `fc_verified_wallet` (joins REP Web wallets via the shared `evm` namespace) |

Cohorts: queries return cohorts (size, provable combined floor, tier histogram), never
individuals, and only at k >= 5.

---

## 4. Three entry points, and how the graph grows in width

A person enters through one of three doors. Each door brings its own layer, and every new
attested source adds attributes and edge types to the same node. The graph grows in **width**
(more attested layers per node), not only in node count.

```
                         +-------------------- REP user node --------------------+
                         |  attested facts, tiers, cohorts, invite position       |
                         +---------^----------------^------------------^----------+
                                   |                |                  |
   EVM wallet (REP Web) -----------+                |                  +---------- Telegram (+ TON)
   wallet -> chain -> protocol                      |                  social: invites, shared groups
   each new chain = a new layer                     |                  assets: TON wallet, gifts,
   each new achievement family = a new layer        |                  premium username, stars
                                                    |
                                       X / Twitter -+
                                       social graph: follows, engagement
                                       signals: Moniscore-style smart / VC /
                                       influencer followers, graph power
```

```mermaid
graph LR
  W[EVM wallet] -->|owns_wallet| U((user))
  W --> C1[chain 1] & C2[chain 2] & Cn[chain n ...]
  U -->|has_achievement| A[achievement families ...]
  X[X account] -->|linked_x| U
  X -->|follows / engages| X2[X account]
  T[Telegram user] -->|invited_by / same_group| T2[Telegram user]
  T -->|owns_wallet| TW[TON wallet] -->|holds_asset| G[gifts, assets]
  F[Farcaster user] -->|verified_wallet| W
```

- **EVM wallet.** Width grows with chains and achievements: every chain a wallet is active on adds
  a `chain` layer with its own protocol edges; every achievement family adds an attested fact.
- **X / Twitter.** Adds a social layer (follows, engagement) and scored signals about who follows
  and mentions the account. Social edges transport weight, they do not mint it.
- **Telegram.** Adds the invite and group layer plus an asset layer via TON (gifts, wallets,
  premium usernames, stars).
- Farcaster links back to the wallet layer through verified addresses.

The notebook (`notebooks/01_explore.ipynb`, section 6) illustrates width growth on the synthetic
graph: coverage rises with each layer, exact-match cohort capacity at k >= 5 peaks and then falls,
and unsealed layers added with equal weight dilute ranking signal.
