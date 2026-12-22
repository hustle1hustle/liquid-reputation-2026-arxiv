"""Loaders for the liquid-reputation-2026-arxiv research graphs.

    pip install -e .
    from rep_graphs import load_synthetic
    G = load_synthetic()                 # networkx.MultiDiGraph, SYNTHETIC (rep-synth v0.1.0)
    data = load_synthetic(as_="pyg")     # torch_geometric HeteroData (needs PyG, optional)

Graphs:
  load_synthetic / load("rep-synth")   SYNTHETIC 10k graph in graphs/synthetic/.
  load_rep_web(path)                   pseudonymized REP Web graph. Not in this repo; pass path= or set REP_WEB_DIR.
  load_telegram(path)                  pseudonymized Telegram launch base, node table, graphs/telegram/.
  load_farcaster                       not distributed (raises NotImplementedError).

Data files are read from the repository checkout, so install with `pip install -e .`.
All schemas are documented in SCHEMA.md at the repo root.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SYNTH = REPO / "graphs" / "synthetic"

TIER_COLS = ["travel_tier", "ai_tier", "mobility_tier", "gaming_tier"]

NOT_DISTRIBUTED_MSG = (
    "{name}: Real REP graphs are not distributed. "
    "Schema and access: README.md (Data), DATACARD.md and PROTOCOL.md."
)


def synthetic_meta() -> dict:
    """meta.json of rep-synth (name, version, counts, ladders)."""
    return json.loads((SYNTH / "meta.json").read_text())


# ---------------------------------------------------------------- tables
def synthetic_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(nodes, edges, room_membership) DataFrames of the SYNTHETIC graph."""
    return (
        pd.read_parquet(SYNTH / "nodes.parquet"),
        pd.read_parquet(SYNTH / "edges.parquet"),
        pd.read_parquet(SYNTH / "room_membership.parquet"),
    )


# ---------------------------------------------------------------- networkx
def _to_nx(nodes: pd.DataFrame, edges: pd.DataFrame, multi: bool, graph_attrs: dict):
    import networkx as nx

    G = nx.MultiDiGraph(**graph_attrs) if multi else nx.DiGraph(**graph_attrs)
    nid = nodes.columns[0]
    G.add_nodes_from((r[nid], {k: v for k, v in r.items() if k != nid})
                     for r in nodes.to_dict("records"))
    attr_cols = [c for c in edges.columns if c not in ("src", "dst")]
    G.add_edges_from((r["src"], r["dst"], {c: r[c] for c in attr_cols})
                     for r in edges.to_dict("records"))
    return G


def load(name: str = "rep-synth", version: str = "0.1.0", **kwargs):
    """Load a graph by dataset name and version. Only rep-synth v0.1.0 ships in this repo."""
    if name == "rep-web":
        return load_rep_web(**kwargs)
    if name == "telegram":
        return load_telegram(**kwargs)
    if name == "farcaster":
        _not_distributed(f"load({name!r})")
    if name != "rep-synth":
        raise ValueError(f"unknown dataset {name!r}; available: 'rep-synth' (in this repo), "
                         "'rep-web' (needs path= or REP_WEB_DIR)")
    have = synthetic_meta()["version"]
    if version != have:
        raise ValueError(f"rep-synth version {version} requested, this checkout has {have}")
    return load_synthetic(**kwargs)


def load_synthetic(as_: str = "networkx", edge_types=("invite", "endorse"),
                   with_rooms: bool = False):
    """SYNTHETIC rep-synth v0.1.0 graph (10,000 nodes, 18,992 edges).

    as_="networkx": MultiDiGraph. Edge attr `type` in {invite, endorse}; invite is
        inviter -> invitee, endorse is giver -> receiver with `giver_band` = giver's max
        attested tier. with_rooms=True adds `room` nodes (node_type="room") and
        `member` edges person -> room.
    as_="pyg": torch_geometric HeteroData with node type "user" (x = attested tiers +
        roadmap bands + taste), edge types (user, invite, user), (user, endorse, user),
        (user, member, room). Raises ImportError naming the install command if PyG is not installed.
    as_="pandas": (nodes, edges, room_membership).
    """
    nodes, edges, mem = synthetic_tables()
    edges = edges[edges["type"].isin(edge_types)]
    if as_ == "pandas":
        return nodes, edges, mem
    if as_ == "pyg":
        return _synthetic_pyg(nodes, edges, mem)
    if as_ != "networkx":
        raise ValueError("as_ must be 'networkx', 'pyg' or 'pandas'")
    G = _to_nx(nodes, edges.drop(columns=["synthetic"]), True,
               {"name": "rep-synth", "version": synthetic_meta()["version"], "label": "SYNTHETIC"})
    for v in G.nodes:
        G.nodes[v]["node_type"] = "user"
    if with_rooms:
        for r in mem.itertuples():
            room = f"room:{r.room_id}"
            G.add_node(room, node_type="room", synthetic=True)
            G.add_edge(r.node_id, room, type="member", weight=1.0, giver_band=-1)
    return G


def _synthetic_pyg(nodes, edges, mem):
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError as e:
        raise ImportError("load_synthetic(as_='pyg') needs torch and torch_geometric: "
                          'pip install -e ".[pyg]" (or see the PyG install guide), or use '
                          "as_='networkx'.") from e
    feat_cols = TIER_COLS + [c for c in nodes.columns if c.endswith("_band")] + \
        [c for c in nodes.columns if c.startswith("taste_")]
    idx = {v: i for i, v in enumerate(nodes["node_id"])}
    data = HeteroData()
    data["user"].x = torch.tensor(nodes[feat_cols].to_numpy(), dtype=torch.float)
    data["user"].node_id = torch.tensor(nodes["node_id"].to_numpy())
    data["user"].feature_names = feat_cols
    arche = sorted(nodes["latent_archetype"].unique())
    data["user"].y = torch.tensor(nodes["latent_archetype"].map(arche.index).to_numpy())
    data["user"].y_names = arche
    for et in ("invite", "endorse"):
        sub = edges[edges["type"] == et]
        if len(sub):
            ei = [[idx[s] for s in sub["src"]], [idx[t] for t in sub["dst"]]]
            data["user", et, "user"].edge_index = torch.tensor(ei, dtype=torch.long)
            if et == "endorse":
                data["user", et, "user"].edge_attr = torch.tensor(
                    sub["giver_band"].to_numpy(), dtype=torch.float).view(-1, 1)
    rooms = sorted(mem["room_id"].unique())
    ridx = {r: i for i, r in enumerate(rooms)}
    data["room"].num_nodes = len(rooms)
    data["user", "member", "room"].edge_index = torch.tensor(
        [[idx[u] for u in mem["node_id"]], [ridx[r] for r in mem["room_id"]]], dtype=torch.long)
    return data


def _not_distributed(name: str):
    raise NotImplementedError(NOT_DISTRIBUTED_MSG.format(name=name))


def load_telegram(path=None) -> pd.DataFrame:
    """Telegram launch base as of 2025-10-09 (real-derived, pseudonymized): one row per user.

    Columns: user_pid, rank, rep_pctl, facts, stars_paid, gifts_level, flag_verified_asset,
    flag_financial_protocol, flag_identity_credential, has_wallet, invite_fanout, acq_source,
    blacklisted_wallet; any value may be "suppressed". The source has no invite edges and no join
    dates, and its ids cannot be joined with REP Web's.
    """
    d = Path(path or REPO / "graphs" / "telegram")
    if not (d / "nodes_tg_user.parquet").exists():
        raise FileNotFoundError(f"load_telegram: no nodes_tg_user.parquet in {d}. The file is real-derived "
                                "and available to named researchers under a data use agreement.")
    return pd.read_parquet(d / "nodes_tg_user.parquet")


def load_farcaster(*_args, **_kwargs):
    """Farcaster invite graph (real-derived). Not distributed."""
    _not_distributed("load_farcaster")


REP_WEB_COLS = ["tier", "facts", "fees", "volume", "join_period", "att_social", "att_onchain", "att_trading"]


def _rep_web_dir(path=None) -> Path:
    import os
    d = Path(path or os.environ.get("REP_WEB_DIR") or REPO / "graphs" / "rep_web")
    if not (d / "nodes_user.parquet").exists():
        raise FileNotFoundError(f"load_rep_web: no nodes_user.parquet in {d}. The REP Web files are "
                                "real-derived and available to named researchers under a data use "
                                "agreement; with a copy, pass path= or set REP_WEB_DIR.")
    return d


def rep_web_tables(path=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(nodes_user, edges_invited_by) DataFrames of the pseudonymized REP Web graph."""
    d = _rep_web_dir(path)
    return pd.read_parquet(d / "nodes_user.parquet"), pd.read_parquet(d / "edges_invited_by.parquet")


def load_rep_web(path=None, as_: str = "networkx"):
    """REP Web invite forest with coarse attested attributes (real-derived, pseudonymized).

    One node per user (user_pid, 16 hex). Columns: tier, facts, fees, volume, join_period and the
    attested profile att_social / att_onchain / att_trading; any value may be "suppressed".
    Edges child_pid -> parent_pid (invited by) with invite_week (ISO week). Every invite edge is
    kept, so the structure re-identifies against the real invite tree (PRIVACY.md); use under the
    data use agreement.

    as_="networkx": DiGraph with edges inviter -> invitee and attribute type="invite".
    as_="pandas": (nodes, edges).
    """
    nodes, edges = rep_web_tables(path)
    if as_ == "pandas":
        return nodes, edges
    if as_ != "networkx":
        raise ValueError("as_ must be 'networkx' or 'pandas'")
    e = pd.DataFrame({"src": edges["parent_pid"], "dst": edges["child_pid"], "type": "invite"})
    G = _to_nx(nodes, e, False, {"name": "rep-web", "label": "REAL-DERIVED, PSEUDONYMIZED"})
    for v in G.nodes:
        G.nodes[v]["node_type"] = "user"
    return G


def homophily_report(G, attrs) -> dict:
    """Attribute assortativity for each attribute on an undirected simple projection."""
    import networkx as nx
    H = nx.Graph(G.subgraph([v for v, d in G.nodes(data=True) if d.get("node_type", "user") == "user"]))
    out = {}
    for a in attrs:
        try:
            out[a] = nx.attribute_assortativity_coefficient(H, a)
        except Exception as exc:  # missing attr, constant attr
            out[a] = f"n/a ({exc.__class__.__name__})"
    return out
