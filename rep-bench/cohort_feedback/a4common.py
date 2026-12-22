"""A4 shared loaders. REAL DATA (pseudonymized REP Web); aggregates only, never prints ids.
Graph construction is imported from bandits/common.py so the graphs are the same as exp1."""
import sys, os, numpy as np, pandas as pd, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "core")))
import datapaths
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "bandits")))   # ahead of core: `common` below is bandits/common.py
from common import forest, giant, quotient, lap  # noqa
R = datapaths.forest_prefix(); AUX = datapaths.aux_prefix()   # --data-dir and --aux-dir; stop with a message on first use if absent

def lvl(s, mp):
    v = s.map(mp).astype(float); v[s == "suppressed"] = np.nan; return v.values

def node_signals():
    n = pd.read_parquet(R + "nodes_user.parquet")
    sig = {"payment": lvl(n.fees, {"none": 0, "lt_100": 1, "gte_100": 1}),
           "onchain_level": lvl(n.att_onchain, {"0": 0, "1": 1, "2+": 2}),
           "social_level": lvl(n.att_social, {"0": 0, "1": 1, "2+": 2}),
           "trading_attested": lvl(n.att_trading, {"0": 0, "1+": 1}),
           "trading_volume_level": lvl(n.volume, {"none": 0, "lt_1k": 1, "1k_100k": 2, "gte_100k": 3})}
    return n, sig

def edges_idx(n):
    e = pd.read_parquet(R + "edges_invited_by.parquet")
    idx = pd.Series(np.arange(len(n)), index=n.user_pid)
    return idx.reindex(e.child_pid).values.astype(int), idx.reindex(e.parent_pid).values.astype(int), e.invite_week.values, idx

def quotient_groups(G):
    """Same quotient as common.quotient, but returns the merge groups {kept node: [members]}."""
    H = nx.Graph(); H.add_nodes_from(G); grp = {v: [v] for v in G}
    for v in list(G):
        leaves = [u for u in G[v] if G.degree(u) == 1 and G.degree(v) > 1]
        if len(leaves) > 1:
            grp[leaves[0]] = list(leaves)
            for u in leaves[1:]: H.remove_node(u); grp.pop(u)
    H.add_edges_from((a, b) for a, b in G.edges() if a in H and b in H)
    return H, grp

def pooled(sig, grp):
    out = {}
    for v, mem in grp.items():
        x = sig[mem]; x = x[~np.isnan(x)]; out[v] = float(x.mean()) if len(x) else np.nan
    return out
