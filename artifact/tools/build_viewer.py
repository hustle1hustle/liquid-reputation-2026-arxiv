#!/usr/bin/env python3
"""Build viewer.html (SYNTHETIC) from graph/ + jolt/ files and viewer.template.html.
Usage: python3 tools/build_viewer.py   (run from the artifact folder)"""
import hashlib, json, os
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
d = json.load(open(f"{root}/graph/graph_export.json"))
lay = json.load(open(f"{root}/graph/layout.json"))
U = d["users"]
def q(v, lo, hi): return [round((x - lo) / (hi - lo) * 4095) for x in v]
lo = min(min(lay["x"]), min(lay["y"])); hi = max(max(lay["x"]), max(lay["y"]))
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
proofs = []
for f in sorted(os.listdir(f"{root}/jolt/proofs")):
    if f.endswith(".bin"):
        b = open(f"{root}/jolt/proofs/{f}", "rb").read()
        proofs.append({"file": f, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
elfs = {f: hashlib.sha256(open(f"{root}/jolt/elf/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(f"{root}/jolt/elf"))}
data = {
  "n": d["meta"]["n"], "meta": d["meta"], "cities": d["cities"], "archetypes": d["archetypes"],
  "ladders": d["ladders"], "aggregates": d["aggregates"], "cohorts": d["cohorts"],
  "samples": d["samples"], "pedersen": d["pedersen"],
  "arch": "".join(str(a) for a in U["arch"]), "city": "".join(B36[c] for c in U["city"]),
  "tiers": {k: "".join(str(t) for t in U[c]) for k, c in [("travel","travelT"),("ai","aiT"),("mob","mobT"),("gam","gamT")]},
  "x": q(lay["x"], lo, hi), "y": q(lay["y"], lo, hi), "invite": U["invite"],
  "comm": {k: "".join(c for c in d["claims"][k]["c"] if c) for k in ["travel","ai","mob","gam"]},
  "jolt": {"transcript": open(f"{root}/jolt/TRANSCRIPT.txt").read(), "proofs": proofs, "elfs": elfs},
}
t = open(f"{here}/viewer.template.html").read()
out = t.replace("__REP_DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
open(f"{root}/viewer.html", "w").write(out)
print("viewer.html", round(len(out) / 1024), "KB")
