# Datacard: rep-synth v0.1.0

One-screen datasheet, after Gebru et al., "Datasheets for Datasets".

| section | |
|---|---|
| **Motivation** | A test bed for the three synthetic harness checks in `tasks/`, one per benchmark question of the paper: predictive validity (B1), manipulation cost (B2) and newcomer ranking (B3) ([README](README.md)). Built to validate the harness. |
| **Composition** | rep-synth. 10,000 nodes and 18,992 edges (9,992 invite, 9,000 endorse), 140 chat rooms, 7 latent archetypes. Node attributes: attested tiers 0 to 4 in four spend contexts (travel, AI, mobility, gaming), seven self-declared bands, an eight-scene taste vector, city, join order. Files and columns: [graphs/synthetic/](graphs/synthetic/), [SCHEMA.md](SCHEMA.md). |
| **Collection** | The generator (seed `0x524550000001`) simulated the graph and all 10,000 profiles, including node 0. It used no personal profile as input. The city and numeric sample values are synthetic. The SYNTHETIC label and the synthetic flag apply to every row, including node 0. The agent simulations of the paper's synthetic world use a different draw, whose account 0 is the profile of a consenting author. Its datasheet is [rep-bench/DATASHEET.md](rep-bench/DATASHEET.md). |
| **Known generator properties** | Endorsement endpoints are drawn almost uniformly, so endorse edges carry almost no homophily. Invite parents are uniform over recent joiners, so fan-out tails are light. Rooms are archetype-biased, so community structure lives in the room layer. For generated profiles, attested tiers derive from the latent archetype; the relevance label of the newcomer-ranking check (`tasks/cold_start/`, B3) follows it only with probability 0.6 (otherwise an independent coin), and the rooms of the predictive-validity check (`tasks/predictive_validity/`, B1) are archetype-biased, so that check is partly circular. |
| **Preprocessing** | Built by `graphs/synthetic/build_synthetic.py` from the generator export that also backs `artifact/`. Node ids are generator indices 0..9999 (id i is `s{i:05d}` in `artifact/graph/`). |
| **Limitations** | The generator is flat: 40.6% of accounts endorse nobody, so one endorsement from such an account carries most of its mass; the top-1% threshold under PPR with attested teleport is 3.86 times the mean score; a link farm multiplies what reaches its target by up to 1/(1 - alpha^2) = 3.60 at alpha = 0.85. The spend numbers of the manipulation-cost check (`tasks/manipulation_cost/`, B2) depend on this flatness and should not be read as properties of real graphs. |
| **Intended uses** | Harness validation, method development, sensitivity analysis against tier noise and misreporting. |
| **Out-of-scope uses** | Any empirical claim about real users. Any claim that attested tiers predict outcomes (circular by construction at zero noise). Re-identification or per-person scoring. |
| **Observed data** | The paper uses the REP Web invite forest (second card) and describes registrations from the Telegram mini-app (third card). |
| **Licence** | CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). |
| **Maintenance** | Version in `graphs/synthetic/meta.json`. Contact the authors via the repository issues. |

# Datacard: REP Web, pseudonymized (not in this repo; available under a data use agreement)

| section | |
|---|---|
| **Motivation** | The real graph behind the benchmark: who invites whom on REP Web, with each user's attested profile. Used by [tasks/real_fanout/](tasks/real_fanout/) for B1 and for the spectral computations of Section 9. |
| **Composition** | REAL-DERIVED, PSEUDONYMIZED. 35,991 users and all 30,808 invite edges (child, parent, ISO week) of the REP Web export of 2026-10-30; invite weeks 2026-W28 to W44 (early access from W28, public launch in September 2026). Node attributes: platform tier, facts, fees, volume, join period and the attested profile (att_social, att_onchain, att_trading), all as coarse buckets. Columns: `rep_graphs.REP_WEB_COLS`; loader: `rep_graphs.load_rep_web(path=...)`. |
| **Protection** | Ids are keyed hashes issued per recipient copy; no handles, wallets, transaction hashes or content; amounts are buckets; every attribute combination covers 5 or more users, smaller cells are `suppressed`. The edge list is the platform's, so the structure is not anonymous: an attacker who holds the real invite tree can re-identify part of it ([PRIVACY.md](PRIVACY.md)). |
| **Access** | REP Web records require a data use agreement. Reported aggregates cover at least five users. The repository includes rep-synth and three synthetic checks. The simulation harness is in [`rep-bench/`](rep-bench/README.md). |
| **Known limits** | No label of quality: task or interaction outcomes and ratings are not recorded, and the platform has never charged or banned a user, so no refunds or bans exist, so quality enters the paper only through simulation. The attested profile in the node file is a snapshot at export time. Attestation weeks exist only for the 8,791 Telegram-linked users, so only for them can the profile be placed in time (`tasks/real_fanout/`), and a week is the week in which the platform recorded the fact, not the week of the behaviour it records: 71.0% of the 241,328 dated rows fall in the user's first dated week, and later weeks are dominated by platform schedule (Section 5.1 of the paper). Users without an inviter have no join date. No claim edges, no logs of delegation between agents, no fee resolution below 100 USD and no campaign identifiers per edge. |

# Datacard: Telegram launch base, pseudonymized (graphs/telegram/)

The repository contains the schema (`graphs/telegram/schema.json`) and excludes the node table (`nodes_tg_user.parquet`).

| section | |
|---|---|
| **Motivation** | The paper describes registrations as of 2025-10-09. It also examines a sample of 49,194 accounts from this base and a separate extract of 3,424,906 registrations dated 2026-12-06. |
| **Cohorts** | The operator reports no overlap between the mini-app and REP Web cohorts. The study uses separately keyed identifiers and does not join the cohorts. The 8,791 Telegram-linked REP Web accounts are a subgroup of REP Web. See [the Telegram appendix](paper-short/sections/telegram.tex). |
| **Composition** | REAL-DERIVED, PSEUDONYMIZED. 3,411,658 registered accounts, node attributes only, as coarse buckets and flags. Columns: `graphs/telegram/schema.json`; loader: `rep_graphs.load_telegram(path=...)`. |
| **Protection** | As for REP Web: keyed-hash ids per recipient copy, buckets, cells under 5 users suppressed. |
| **Access** | Access to the launch base requires a data use agreement. |
| **Ongoing** | Summary and planned studies: [tasks/telegram_base/](tasks/telegram_base/). |

