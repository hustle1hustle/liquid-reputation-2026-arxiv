# Datasheet: the synthetic graph (`data/synthetic/graph_export.public.json`)

One-screen datasheet, after Gebru et al., "Datasheets for Datasets". The file is the generator
export on which the synthetic-world tables of the paper were computed, with the parts listed under
"What was removed" taken out. Label: SYNTHETIC, with one exception stated under "Collection".

| section | |
|---|---|
| **Motivation** | A test bed for the benchmark's three questions: predictive validity (B1), attack profit (B2) and newcomer discovery (B3). Built to validate the harness and to let anyone run it without private data. |
| **Composition** | 10,000 accounts and 18,992 edges (9,992 invite, 9,000 endorse), 7 latent archetypes. Per account: levels 0 to 4 in four spend contexts (travel, AI services, mobility, gaming), levels 0 to 4 on seven further platform slots, an eight-scene taste vector, the inviter. Fields and ranges: see below. |
| **Collection** | Seeded generator, seed `0x524550000001`. Every value, invite and endorsement is drawn by the generator, except those of one account. **Account 0 is set by hand to the attested profile of one of the paper's authors, with that author's consent.** It is carried as levels only (archetype, the four context levels, the seven platform levels, the taste vector) together with its edges. Its levels are real: with the tier floors in `ladders` they give lower bounds on that person's spend in four contexts (in USD, trips or hours, as the ladder states) and activity levels on seven named services. Its edges are not real: account 0 is the first account, so it has no inviter, and the invites and endorsements that reach it were drawn by the generator like every other edge and encode no real relationship. The account is identifiable in practice, since the paper names its authors.  The file is under CC BY 4.0, which cannot be withdrawn once the file is public; the author consented knowing that. No amount, commitment or opening of this or any other account is in the file. No other real person, account or record is in the data. |
| **What was removed, and why** | The export as written by the generator also held (a) a `samples` block: for 24 sampled claims, an exact value in one context with the Pedersen commitment to it and its opening (blinding value); (b) an `aggregates` block: per context, a count, a level histogram and the exact sealed sum of the committed values; (c) in `meta`: a transparency-log root and timing fields. (a) contains an exact amount of account 0. (b) contains exact sums from which an individual amount could be derived by differencing. Neither is read by the harness. All three were removed; `meta` keeps `n`, `seed` and a rewritten note. Every kept column is identical, value for value, to the export the simulations read. Also removed, for every account, because no simulation reads them: the city index with the list of city names, and the two chat-room indices. |
| **Known generator properties** | Endorsement endpoints are drawn almost uniformly, so endorse edges carry almost no homophily. Invite parents are drawn among recent joiners, so fan-out tails are light (largest fan-out 10). Context levels derive from the latent archetype, so any task that scores them against the archetype is circular unless noise is added. |
| **Limitations** | The generator is flat: 40.9% of accounts endorse nobody, so one endorsement from such an account carries most of its mass; a link farm multiplies what reaches its target by up to 1/(1 - alpha^2) = 3.60 at alpha = 0.85. Spend numbers computed on this graph depend on this flatness and should not be read as properties of real graphs. |
| **Ground truth** | Planted. The harness sets match quality between a requester and a provider to the cosine of their archetypes' standardised parameter profiles, rescaled to [0.15, 1], and draws individual reliability from Beta(5, 2) independently of every signal (`core/worlds.py`). `arch` is the generator's hidden type: use it for evaluation only. |
| **Intended uses** | Harness validation, method development, sensitivity analysis, reproduction of the paper's synthetic-world tables. |
| **Out-of-scope uses** | Any empirical claim about real users. Any claim that attested levels predict outcomes (circular by construction at zero noise). Re-identification or per-person scoring, of account 0 in particular. These are requests: the licence does not bind a user to them. |
| **Relation to the paper's numbers** | This is the graph the paper's synthetic-world results were computed on. What was reproduced from a clean copy of this package, per item, is in `REPRODUCE.md`. In short: the stored per-seed outputs behind groups A to E were reproduced bit for bit in the pass of 2026-11-11 on the pinned versions, except three analyses whose Monte Carlo means and interval ends match to about two digits; the fresh-window design (group H) was compared at printed precision in an earlier pass on other versions; the plug-in scorecard (group I) and the many-arm table (group J) were added later and have not been through a reproduction pass. The cohort simulators of groups F and G do not read this file. |
| **Licence** | CC BY 4.0 (`LICENSE-DATA`). |
| **Maintenance** | Contact the authors via the repository issues. |

## File

`data/synthetic/graph_export.public.json`, 915 kB (915,167 bytes), one JSON object with exactly these keys:

| key | type | content |
|---|---|---|
| `meta` | object | `n` (10000), `seed` (string, `0x524550000001`), `note` |
| `scenes` | list of 8 strings | names of the taste dimensions `t0` to `t7` |
| `archetypes` | list of 7 strings | names of the latent archetypes; `users.arch` indexes it |
| `extra_names` | list of 7 strings | names of the seven platform slots (`github`, `linkedin`, `strava`, `chess`, `duolingo`, `amazon`, `luma`). The names label synthetic slots; no data from those platforms are involved, except the levels of account 0 |
| `ladders` | object | per spend context (`travel`, `ai`, `mob`, `gam`): `floors`, the lower bound of each level, and `unit` (cents, cents, trips, hours) |
| `users` | object of 21 lists, each of length 10,000 | one column per field, position = account index 0 to 9999 = join order |
| `reps` | list of 9,000 triples | endorsement edges `[giver, receiver, band]` |

Columns of `users` and their ranges in this file:

| column | range | meaning |
|---|---|---|
| `arch` | 0 to 6 | latent archetype (index into `archetypes`) |
| `travelT` | 0 to 4 | level in the travel spend context (0 = no attested fact) |
| `aiT`, `mobT`, `gamT` | 0 to 3 | level in the AI, mobility and gaming contexts |
| `github`, `linkedin`, `strava`, `chess`, `duolingo`, `amazon`, `luma` | 0 to 4 | level on each platform slot |
| `t0` to `t7` | 0 to 9 | taste for each scene |
| `invite` | -1 to 9970 | index of the inviter; -1 for the 8 roots; always smaller than the account's own index |

`reps`: giver and receiver are account indices (0 to 9998, no self-endorsement, one repeated pair);
the third entry is a level 0 to 4 written by the generator. The harness reads the first two.

What the harness reads: `meta.n`, `users` (all columns),
`extra_names`, `ladders` and `reps` (`core/worlds.py`, function `playground_raw`).

## How the file was made

A script outside the package strips the generator export (keeps the seven keys above, rewrites
`meta`, drops the city and chat-room columns) and a test, also outside the package, fails if the keys `samples`, `aggregates` or `log_root`, or any key beyond the
list above, are present. The generator source is not released.

A second draw of the same generator (rep-synth v0.1.0) is in `../graphs/synthetic/`. All of its profiles, account 0
included, are drawn by the generator. No code in this directory reads it.
