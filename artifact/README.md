# SYNTHETIC REP graph and proofs, for researchers

The graph in `graph/` is rep-synth v0.1.0, the same build as `graphs/synthetic/`
(parquet, integer ids: node `s01234` here is `node_id` 1234 there). Its id format here lets every node carry a sealed claim.

The seeded simulation generated the graph and all 10,000 profiles, including node 0 (`s00000`). It used no personal profile as input. The city and numeric sample values are synthetic. The SYNTHETIC label and the synthetic flag identify the benchmark dataset. They apply to every row, including node 0.
The cryptographic substrate that sealed it is real production code. Nothing needs to be built.

| path | what | size |
|---|---|---|
| `viewer.html` | one self-contained page: the 10k graph, k-anon cohort answers, Pedersen checks computed in the browser, the recorded Jolt verification | 1.5 MB |
| `graph/nodes.csv` | 10,000 nodes: archetype, city, public tier per context, extra bands, taste vector, chat rooms, layout x/y | 0.8 MB |
| `graph/edges.csv` | 18,992 edges: 9,992 invite (tree) + 9,000 endorsement (with giver band) | 0.4 MB |
| `graph/claims.csv` | 20,144 sealed claims: node, context, tier, BN254 Pedersen commitment, nullifier. No values. | 2.8 MB |
| `graph/cohorts.json` | 8 business questions answered by the real aggregate, plus per-context aggregates | 8 KB |
| `graph/substrate.json` | log root, inclusion check, Pedersen generators G and H, 24 sample openings (v, seed, scalar r) | 12 KB |
| `graph/graph_export.json` | the raw generator export (all of the above in one file) | 3.3 MB |
| `jolt/proofs/*.bin` | 10 Jolt proof bundles (3 day proofs, 3 answers, 4 forged) | 85 KB each |
| `jolt/bin/partner-verify-macos-arm64` | prebuilt verifier, macOS arm64, ad-hoc signed, stripped, build paths remapped | 3.6 MB |
| `jolt/elf/*.elf` | the two guest programs the proofs are about (RISC-V) | 30 KB, 23 KB |
| `jolt/verify.sh` | one command that runs every check | |
| `jolt/TRANSCRIPT.txt` | recorded output of `verify.sh` from an empty cache | |
| `tools/` | the scripts that produced the CSVs and the viewer | |

## What is real

- **Pedersen commitments on BN254 G1.** `C = v*G + r*H`, H derived nothing-up-my-sleeve (try-and-increment over BLAKE3), r derived from a per-claim seed. 20,144 commitments, one per (node, context) claim.
- **Nullifiers.** Source-scoped nullifiers (scheme 2) from the identity chain: a node's nullifiers in two contexts cannot be joined without its secret.
- **BLAKE3 Merkle log.** 2,500 ContextClaim leaves appended to the real append-only log; the export carries the root and a verified inclusion proof. The log fsyncs per record, which is why only a sample is appended.
- **Homomorphic aggregate with k = 5.** Each cohort answer is count, tier histogram, provable combined floor (sum of tier floors) and the sealed sum of the members' commitments. Under 5 members, nothing is published.
- **Jolt proofs.** zkVM proofs with BlindFold zk under a deterministic, transparent Dory URS. The review rows are private input; the verifier never sees one.

## What is synthetic

- All 10,000 generated profiles (seeded PRNG, seed `0x524550000001`). Node ids are `s00000` to `s09999`.
- Claim provenance is deliberately empty: `source_id` = unknown, `derivation_id` = unknown, `evidence_time` is a constant.
- The store (`synthetic-store.example`), products and review rows behind the Jolt proofs (seeded PRNG).
- The roots were never anchored to a timestamp calendar or Bitcoin. The verifier says `[SKIP] anchoring` instead of pretending.

## Verify the Jolt proofs

From `artifact/`, run either command.

```bash
./jolt/verify.sh          # three honest days and five negative test cases
./jolt/verify.sh quick    # day 3 answer
```

If macOS blocks the verifier, leave your security settings in place and read the [recorded run](jolt/TRANSCRIPT.txt). The transcript shows the output of an earlier run.

The verifier should exit 0 on each honest day, with `==> SHOW` on days 1 and 3 and `==> NO UPDATE` on day 2. Each proof should be marked `[PASS]`. The five negative cases cover an edited answer, a dropped review, the wrong product, a stale answer and a review deleted overnight. Each requires exit 1 and `==> NOT SHOWN`. The wrapper stops at the first command error or unexpected result. It exits 0 when all selected cases match.

The first run takes about a minute to derive the Dory URS deterministically (sizes 2^20 to 2^26) and saves it in your user cache directory (`~/.cache/dory/` or `~/Library/Caches/dory/`). Later runs take seconds.

What the proofs establish: the cohort answer ("N buyer accounts with T3+ travel: X would buy again") was computed over every row of the product in the committed snapshot, with k, lattice and time rules enforced inside the guest; the day snapshot is sorted and nothing was deleted since the previous day. What they do not establish: that the rows were admitted honestly (only buyers, one review per order).

Program ids the verifier pins (sha256 over the ELF hash and the memory layout): answer `1af5ca4d967237c97f9389d47e939997b2bfe83686d7479e5f653972ca67a73e`, day `3b5847074a8a60a5944144e88b310fdbf0ed0d624a6b0fabd0bde4bf4ebcaf28`. The guest ELFs hash to `4119f375b04954f25a1c17e88270e0abfec58cc1050b9c817dbb869b727033c8` (review_cohort) and `8e5245e406a671a54658f3748c74fcb72cd3d7f4bb0ddae3b783312dad782fcd` (snapshot_day); `verify.sh` prints both.

**Linux.** Linux path pending. For now the verifier ships for macOS arm64 only; on other machines, read the recorded run in `jolt/TRANSCRIPT.txt`.

## Load the graph in Python

```python
import pandas as pd, networkx as nx

nodes  = pd.read_csv("graph/nodes.csv")    # SYNTHETIC
edges  = pd.read_csv("graph/edges.csv")
claims = pd.read_csv("graph/claims.csv")

G = nx.from_pandas_edgelist(edges, "src", "dst", edge_attr=["type", "giver_band"], create_using=nx.DiGraph)
nx.set_node_attributes(G, nodes.set_index("id").to_dict("index"))

# a cohort answer, the way a business sees it: counts, floor, histogram, never ids
import json
ladders = json.load(open("graph/cohorts.json"))["ladders"]
cut = nodes[(nodes.travel_tier >= 3) & (nodes.city == "Lisbon")]
count = len(cut)
if count >= 5:
    floors = ladders["travel"]["floors"]          # cents, per tier T1..T5
    print(count, sum(floors[t - 1] for t in cut.travel_tier), cut.travel_tier.value_counts().sort_index().to_dict())
```

Checking the commitments yourself: `substrate.json` gives G, H (arkworks compressed G1, 32 bytes little-endian x, top bit set when y is the larger root) and 24 openings with the scalar `rs`; `C == v*G + rs*H` for each. Summing the commitments in `claims.csv` for a cohort reproduces the `sealed_sum` in `cohorts.json`. `viewer.html` does both in plain JavaScript BigInt.

## Notes

- The viewer holds every node's public tiers, so it can answer any cut; a REP deployment answers only through the aggregate. The graph view shows benchmark nodes for orientation; cohort answers in the console never list members.
- Regenerating the graph needs the REP substrate repository (generator `rep-playground`); the seed above makes it reproducible.
