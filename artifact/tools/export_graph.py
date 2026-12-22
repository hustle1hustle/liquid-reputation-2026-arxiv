#!/usr/bin/env python3
"""SYNTHETIC graph export: graph_export.json (from the patched rep-playground
generator) -> CSV + JSON files for analysis, plus a precomputed 2D layout.

All 10,000 profiles are synthetic. Replaying the seeded generator reproduces every profile, including node 0 and its published numeric sample, with no personal profile as input.
Generator seed 0x524550000001.
Usage: python3 export_graph.py <graph_export.json> <out_dir>
"""
import csv, json, math, os, random, sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
d = json.load(open(src))
U = d["users"]; n = d["meta"]["n"]
arch, city = U["arch"], U["city"]
CTX = [("travel", "travelT"), ("ai", "aiT"), ("mob", "mobT"), ("gam", "gamT")]
nid = lambda i: f"s{i:05d}"

# ---- layout: archetype clusters, city sub-clusters, deterministic jitter ----
rng = random.Random(7)
na = len(d["archetypes"]); nc = len(d["cities"])
counts = [arch.count(a) for a in range(na)]
centers = []
for a in range(na):
    ang = 2 * math.pi * a / na - math.pi / 2
    centers.append((math.cos(ang) * 0.62, math.sin(ang) * 0.62))
xs, ys = [], []
for i in range(n):
    a, c = arch[i], city[i]
    cx, cy = centers[a]
    rad = 0.075 * math.sqrt(counts[a] / max(counts)) * 2.6
    ang = 2 * math.pi * c / nc
    sx, sy = cx + math.cos(ang) * rad * 0.62, cy + math.sin(ang) * rad * 0.62
    s = rad * 0.22
    xs.append(round(sx + rng.gauss(0, s), 4)); ys.append(round(sy + rng.gauss(0, s), 4))

with open(f"{out}/nodes.csv", "w", newline="") as f:
    w = csv.writer(f)
    hdr = ["id", "archetype", "city", "travel_tier", "ai_tier", "mobility_tier", "gaming_tier"]
    hdr += [f"band_{e}" for e in d["extra_names"]] + [f"taste_{s}" for s in d["scenes"]]
    hdr += ["room1", "room2", "x", "y"]
    w.writerow(hdr)
    for i in range(n):
        row = [nid(i), d["archetypes"][arch[i]], d["cities"][city[i]]]
        row += [U[k][i] for _, k in CTX]
        row += [U[e][i] for e in d["extra_names"]]
        row += [U[f"t{k}"][i] for k in range(8)]
        row += [U["room1"][i], U["room2"][i], xs[i], ys[i]]
        w.writerow(row)

with open(f"{out}/edges.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["src", "dst", "type", "giver_band"])
    for i, p in enumerate(U["invite"]):
        if p >= 0:
            w.writerow([nid(p), nid(i), "invite", ""])
    for a, b, band in d["reps"]:
        w.writerow([nid(a), nid(b), "endorse", band])

names = {"travel": "travel", "ai": "ai_spend", "mob": "mobility", "gam": "gaming"}
tierkey = dict(CTX)
with open(f"{out}/claims.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["node", "context", "tier", "commitment_bn254", "nullifier"])
    for k, col in d["claims"].items():
        for i in range(n):
            if col["c"][i]:
                w.writerow([nid(i), names[k], U[tierkey[k]][i], col["c"][i], col["null"][i]])

json.dump({"label": "SYNTHETIC", "k": 5, "cohorts": d["cohorts"], "aggregates": d["aggregates"],
           "ladders": d["ladders"], "cities": d["cities"], "archetypes": d["archetypes"]},
          open(f"{out}/cohorts.json", "w"), indent=1)
json.dump({"label": "SYNTHETIC", "meta": d["meta"], "pedersen": d["pedersen"], "samples": d["samples"]},
          open(f"{out}/substrate.json", "w"), indent=1)
json.dump({"x": xs, "y": ys}, open(f"{out}/layout.json", "w"), separators=(",", ":"))
print("nodes", n, "edges", sum(1 for p in U["invite"] if p >= 0) + len(d["reps"]))
