# Privacy

REP Web account data are not in this repository. They are available to researchers under a data use agreement.
The Telegram node table is not in this repository since 5 December 2026; only its schema remains in `graphs/telegram/schema.json`.
In a recipient copy, ids are keyed hashes whose key stays with the data owner, there are no handles, wallets, transaction hashes or content, amounts are buckets,
and every published attribute combination covers at least 5 users. The REP Web invite structure
is the platform's and is not anonymous (see the structural attack below), so a recipient copy is shared
under the data use agreement. Results in
`tasks/real_fanout/` and `figures/hero.png` are aggregates over at least 37 users.
`rep-bench/data/synthetic/` holds one real profile. Account 0 is set by hand to the attested profile of one of the authors, with that
author's consent, as levels only, with no amount, date or location ([datasheet](rep-bench/DATASHEET.md)).
The rep-synth graph (`graphs/synthetic/`) and all of its 10,000 profiles, including node 0, are synthetic. The seeded simulation
used no personal profile as input. It generated the city and numeric sample values. Hex strings in
`artifact/` and `graphs/synthetic/` are commitments, Merkle roots, program hashes and blinding
scalars over benchmark inputs, not transaction hashes or addresses.

This document describes the method we use to decide whether a graph derived from real users can
leave our infrastructure, and the measurement that shaped it.

## Threat model

The attacker holds a public or semi-public copy of the source graph with handles, plus any
attribute the release publishes. This is the seed-and-propagate setting of Narayanan and
Shmatikov (2009) and the structural-query setting of Hay et al. (2008). For the internal samples
measured below, the source graph has been viewable with handles, so we assume the attacker holds
it.

## What re-keying and bucketing do and do not protect

A real-derived graph is pseudonymized (re-keyed ids, bucketed attributes): ids are replaced by a
truncated keyed hash whose key is never published, handles, addresses and content are dropped,
amounts become buckets, time is coarsened to ISO week, and every published attribute combination
has at least 5 rows. That protects identifiers. It does not protect structure: the edge list is
the source edge list with new labels.

## Structural attack (internal samples, 2026-10-30)

We attacked two internal pseudonymized invite-graph samples (Telegram and Farcaster, both
satisfying k >= 5 on their published attribute buckets) with the attacker above. The attacker
rebuilds the source graph, recomputes the same buckets, runs Weisfeiler-Lehman colour refinement
over in- and out-neighbours on both graphs, and matches nodes whose colour is unique.

| attack | Telegram, 17,084 nodes, 5,332 edges | Farcaster, 24,853 nodes, 24,852 edges |
|---|---|---|
| exact (out, in) degree, unique | 47 (0.28%) | 50 (0.20%) |
| WL structure only, unique | 229 (1.34%); 6.44% of the 3,554 nodes with an edge | 2,492 (10.03%) |
| WL structure + buckets, unique | 1,579 (9.24%) | 7,774 (31.28%) |
| WL structure + buckets, class < 5 | 2,599 (15.21%) | 11,556 (46.50%) |
| top 10 / top 20 inviters unique (degree alone) | 10 / 20 | 10 / 20 |

- Refinement: WL rounds to convergence, counting the final round that splits nothing: Telegram 4 (structure only) and 3 (with buckets); Farcaster 8 and 5. The counts are the same on the pseudonymized and source graphs.
- Initial colours: in the structure-only variant every node starts with the same colour. In the buckets variant the published bucket tuple seeds the initial colour, with rare tuples set to "suppressed" on the source side to match the release.
- Every unique match was checked against the true mapping; precision 1.0.
- The full attack runs in about 50 s on a laptop.

Reading: attribute k-anonymity does not bound re-identification on a graph. The largest hubs fall
to their exact out-degree alone, and their subtrees follow. These samples are pseudonymized, not
anonymous, and are not distributed.

## The k rule

k = 5. No published attribute combination, cohort answer, aggregate or table cell describes fewer
than 5 people. Smaller cells are suppressed (value `suppressed`) or merged. For graphs, a node's
structural signature must also not be rarer than 5 in the released graph when compared with
anything an attacker can obtain.

k >= 5 is a minimum cell size, not a guarantee against differencing. Cohort answers come from a
fixed, pre-declared query set.

## Access

Access to anything derived from real users is per dataset and per recipient, under a data use
agreement. Contact the authors.

## References

- A. Narayanan and V. Shmatikov. De-anonymizing social networks. IEEE Symposium on Security and
  Privacy, 2009.
- M. Hay, G. Miklau, D. Jensen, D. Towsley and P. Weis. Proceedings of the VLDB Endowment 1(1),
  2008 (resisting structural re-identification in social networks).
