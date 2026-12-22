"""Part 3(b) (REAL DATA, counts only): identifiability by differencing across natural release families in the
pseudonymized REP Web node table. A family is a set of cells (attribute-value combinations); a user with a
'suppressed' value in a family's column is in none of its cells; only cells with 5 or more users are released.
Atoms = groups of users with the same membership pattern across the released cells. With H the cell-by-atom
incidence matrix (entries 0/1) the indicator of an atom is recoverable by differencing when e_atom is in the row
space of H; then the atom's outcome sum and count, hence its mean, are fixed linear combinations of released cell
sums. A user is exactly identifiable when that atom has size 1; an atom of size 2 to 4 breaks the cell floor of 5.
Prints and writes counts only.
Run: python -I part3b_real_cells.py"""
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, ".")
from a4common import R
n = pd.read_parquet(R + "nodes_user.parquet"); KMIN = 5
FAM = {"class": ["tier"], "class_x_fee": ["tier", "fees"], "join_period": ["join_period"], "attestation_levels": ["att_social", "att_onchain", "att_trading"],
       "facts": ["facts"], "volume": ["volume"]}
def cells(cols):
    ok = ~(n[cols] == "suppressed").any(axis=1); key = n[cols].astype(str).agg("|".join, axis=1).where(ok)
    vc = key.value_counts(); key = key.where(key.map(vc).fillna(0) >= KMIN); return key
keys = {f: cells(c) for f, c in FAM.items()}
def audit(fams):
    K = pd.concat([keys[f].rename(f) for f in fams], axis=1).fillna("-")
    pat = K.agg("||".join, axis=1); atoms = pat.value_counts(); ai = {a: i for i, a in enumerate(atoms.index)}
    rep = K.groupby(pat).first().loc[atoms.index]
    rows = []
    for f in fams:
        for cell in sorted(set(rep[f]) - {"-"}): rows.append((rep[f] == cell).values.astype(float))
    H = np.array(rows); rk = int(np.linalg.matrix_rank(H)); P = np.linalg.pinv(H) @ H
    inrow = np.linalg.norm(np.eye(len(atoms)) - P, axis=1) < 1e-7; sz = atoms.values
    cov = (H.sum(0) > 0)
    return {"families": fams, "released_cells": int(len(H)), "smallest_released_cell": int((H @ sz).min()), "users_in_no_released_cell": int(sz[~cov].sum()),
            "atoms": int(len(atoms)), "rank": rk, "smallest_atom": int(sz.min()), "atoms_below_5": int((sz < 5).sum()), "users_in_atoms_below_5": int(sz[sz < 5].sum()),
            "atoms_recoverable_by_differencing": int(inrow.sum()), "users_in_recoverable_atoms": int(sz[inrow].sum()),
            "recoverable_atoms_of_size_1 (users exactly identifiable)": int((inrow & (sz == 1)).sum()),
            "recoverable_atoms_of_size_2_to_4": int((inrow & (sz > 1) & (sz < 5)).sum()), "users_in_recoverable_atoms_of_size_2_to_4": int(sz[inrow & (sz > 1) & (sz < 5)].sum()),
            "smallest_recoverable_atom": int(sz[inrow].min()) if inrow.any() else None,
            "median_recoverable_atom": float(np.median(sz[inrow])) if inrow.any() else None}
out = {"label": "REAL DATA: REP Web pseudonymized node table, counts only", "users": int(len(n)), "cell_floor": KMIN, "family_columns": FAM, "audits": {}}
base = ["class", "class_x_fee", "join_period", "attestation_levels"]
sets = [[f] for f in base] + [list(c) for r in (2, 3, 4) for c in itertools.combinations(base, r)] + [base + ["facts"], base + ["facts", "volume"]]
for fs in sets:
    a = audit(fs); out["audits"]["+".join(fs)] = a
    print("+".join(fs), {k: v for k, v in a.items() if k != "families"})
# the release table itself: the full attribute tuple
full = n.drop(columns="user_pid").astype(str).agg("|".join, axis=1).value_counts()
out["full_attribute_tuple"] = {"distinct_tuples": int(len(full)), "smallest_tuple_group": int(full.min()), "tuples_below_5": int((full < 5).sum())}
print(out["full_attribute_tuple"]); json.dump(out, open("results_part3b_real_cells.json", "w"), indent=1)
