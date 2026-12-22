"""Build rep-synth v0.1.0 (SYNTHETIC) as parquet from the artifact generator export.

Source: artifact/graph/graph_export.json, the seeded generator export (seed 0x524550000001)
that also backs artifact/. All 10,000 profiles are synthetic. Replaying the seeded generator reproduces every profile, including node 0 and its published numeric sample, with no personal profile as input. Node ids are
the generator indices 0..9999; node_id i here is id s{i:05d} in artifact/graph/*.csv.

Run:  python graphs/synthetic/build_synthetic.py [path/to/graph_export.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "artifact" / "graph" / "graph_export.json"
VERSION = "0.1.0"

TIER_COLS = {"travelT": "travel_tier", "aiT": "ai_tier", "mobT": "mobility_tier", "gamT": "gaming_tier"}


def profile_provenance(node_ids, meta: dict) -> tuple[list[str], dict]:
    """Apply the documented rep-synth v0.1.0 mapping by generator ID."""
    ids = list(node_ids)
    if (meta.get("seed") != "0x524550000001" or meta.get("n") != 10_000
            or len(ids) != 10_000 or any(type(i) is not int for i in ids)
            or set(ids) != set(range(10_000))):
        raise ValueError("unexpected rep-synth export, review profile provenance")
    origins = ["synthetic"] * len(ids)
    return origins, {
        "graph": "simulated",
        "profile_column": "profile_origin",
        "author_based_node_ids": [],
        "profiles": {key: origins.count(key) for key in ("author_based", "synthetic")},
    }


def main() -> None:
    import pandas as pd

    d = json.loads(SRC.read_text())
    u = d["users"]
    n = d["meta"]["n"]
    arche, cities, scenes = d["archetypes"], d["cities"], d["scenes"]

    rows = []
    for i in range(n):
        r = {
            "node_id": i,
            "join_order": i,  # generation order; invite parents are always earlier
            "latent_archetype": arche[u["arch"][i]],
            "city": cities[u["city"][i]],
        }
        for src, dst in TIER_COLS.items():
            r[dst] = int(u[src][i])
        for name in d["extra_names"]:
            r[f"{name}_band"] = int(u[name][i])
        for k, s in enumerate(scenes):
            r[f"taste_{s}"] = int(u[f"t{k}"][i])
        r["invite_parent"] = int(u["invite"][i])
        r["synthetic"] = True
        rows.append(r)
    nodes = pd.DataFrame(rows)
    nodes["verified_mass"] = nodes[list(TIER_COLS.values())].sum(axis=1)
    nodes["max_verified_tier"] = nodes[list(TIER_COLS.values())].max(axis=1)

    # Preserve the legacy benchmark flag and append non-feature metadata.
    origins, provenance = profile_provenance(nodes["node_id"].tolist(), d["meta"])
    nodes["profile_origin"] = origins

    edges = [{"src": int(p), "dst": i, "type": "invite", "weight": 1.0, "giver_band": -1}
             for i, p in enumerate(u["invite"]) if int(p) >= 0]
    edges += [{"src": int(f), "dst": int(t), "type": "endorse", "weight": 1.0, "giver_band": int(b)}
              for f, t, b in d["reps"]]
    edges = pd.DataFrame(edges)
    edges["synthetic"] = True

    mem = [{"node_id": i, "room_id": int(u[col][i])}
           for i in range(n) for col in ("room1", "room2") if int(u[col][i]) != 0]
    mem = pd.DataFrame(mem).drop_duplicates()
    mem["synthetic"] = True

    nodes.to_parquet(HERE / "nodes.parquet", index=False)
    edges.to_parquet(HERE / "edges.parquet", index=False)
    mem.to_parquet(HERE / "room_membership.parquet", index=False)

    meta = {
        "name": "rep-synth",
        "version": VERSION,
        "label": "SYNTHETIC",
        "provenance": provenance,
        "source": "artifact/graph/graph_export.json (seeded generator, seed %s). All 10,000 profiles are synthetic. Replaying the seeded generator reproduces every profile, including node 0 and its published numeric sample, with no personal profile as input." % d["meta"]["seed"],
        "counts": {
            "nodes": len(nodes),
            "edges": len(edges),
            "edges_by_type": {k: int(v) for k, v in edges["type"].value_counts().items()},
            "room_memberships": len(mem),
            "rooms": int(mem["room_id"].nunique()),
        },
        "ladders": d["ladders"],
        "scenes": scenes,
        "archetypes": arche,
    }
    (HERE / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["counts"], indent=2))


if __name__ == "__main__":
    main()
