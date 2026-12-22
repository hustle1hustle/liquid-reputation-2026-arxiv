# rep-synth v0.1.0 (SYNTHETIC)

One seeded simulation generated the graph and all 10,000 profiles, including node 0. It used no personal profile as input.
The city and numeric sample values are synthetic.
The SYNTHETIC label and the synthetic flag identify this dataset. They apply to every row, including node 0. The paper's synthetic tables use a different draw, [`rep-bench/data/synthetic/`](../../rep-bench/data/synthetic/).
The generator uses seed `0x524550000001`. It is the same build as
[`artifact/graph/`](../../artifact/graph/), stored as parquet with integer ids: `node_id` i here is
`s{i:05d}` there. Version: `meta.json` `version`.

| file | rows | what |
|---|---|---|
| `nodes.parquet` | 10,000 | one row per account |
| `edges.parquet` | 18,992 | 9,992 `invite` (inviter -> invitee) + 9,000 `endorse` (giver -> receiver) |
| `room_membership.parquet` | 7,684 | account -> chat room (140 rooms), bipartite |
| [`legacy-provenance.json`](legacy-provenance.json) | | companion mapping for the shipped `nodes.parquet`, by `node_id`, with the file’s SHA-256 digest |
| `meta.json` | | name, version, counts and tier ladders |
| `build_synthetic.py` | | rebuilds the files from `artifact/graph/graph_export.json` |

Use the companion mapping for profile origin in the shipped table. Regenerated `nodes.parquet` also includes `profile_origin`, set to `synthetic` for all 10,000 rows.
In the shipped `legacy-provenance.json` and in regenerated `meta.json`, `provenance.author_based_node_ids` is `[]`. The counts in `provenance.profiles` are `author_based = 0` and `synthetic = 10000`.

Column definitions: [SCHEMA.md](../../SCHEMA.md). Tier ladder: [tasks/TIERS.md](../../tasks/TIERS.md).

## Load

```python
# pip install -e .   (from the repo root)
from rep_graphs import load_synthetic
G = load_synthetic()                    # networkx.MultiDiGraph
G = load_synthetic(with_rooms=True)     # + room nodes and member edges
data = load_synthetic(as_="pyg")        # HeteroData if torch_geometric is installed
```

## Known properties of the generator (read before drawing conclusions)

- Endorsement endpoints are drawn almost uniformly, so endorse edges carry almost no homophily or
  link structure. 40.6% of accounts give no endorsement and 36.6% give one.
- Invite parents are uniform over recent joiners, so fan-out tails are light.
- Rooms are archetype-biased, so the room layer is where community structure lives.
- Attested tiers are drawn from `latent_archetype`. Tasks that score them against
  the archetype are circular unless noise is added (`sigma` in `rep_graphs.experiment`).
- `latent_archetype` is the generator's hidden type. Use it as ground truth for evaluation only.
