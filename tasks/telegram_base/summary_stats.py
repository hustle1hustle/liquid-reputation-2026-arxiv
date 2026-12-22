"""Aggregate summary of the Telegram launch base (graphs/telegram/). Aggregates only; every
reported cell covers at least K users, smaller cells are merged into "<5"."""
import json
from pathlib import Path

import pandas as pd

K = 5
REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results.json"


def dist(s: pd.Series) -> dict:
    vc = s.astype(str).value_counts()
    n = int(vc.sum())
    out, small = {}, 0
    for k, v in vc.sort_index().items():
        if v >= K:
            out[k] = {"users": int(v), "share": round(v / n, 4)}
        else:
            small += int(v)
    if small:
        out["<5 merged"] = {"users": "<5" if small < K else small}
    return out


def main() -> None:
    df = pd.read_parquet(REPO / "graphs" / "telegram" / "nodes_tg_user.parquet")
    res = {"users": int(len(df)), "as_of": "2025-10-09", "k_min": K, "columns": {}}
    for c in ["rank", "rep_pctl", "facts", "stars_paid", "gifts_level", "flag_verified_asset",
              "flag_financial_protocol", "flag_identity_credential", "has_wallet",
              "invite_fanout", "blacklisted_wallet"]:
        res["columns"][c] = dist(df[c])
    acq = df["acq_source"].astype(str)
    camp = acq[~acq.isin(["none", "multi", "suppressed"])]
    vc = camp.value_counts()
    res["acq_source"] = {
        "campaigns_with_ge5_users": int((vc >= K).sum()),
        "users_in_campaigns": int(len(camp)),
        "none": int((acq == "none").sum()),
        "multi": int((acq == "multi").sum()),
        "suppressed": int((acq == "suppressed").sum()),
        "largest_campaign_share": round(float(vc.iloc[0] / len(df)), 4) if len(vc) else 0.0,
    }
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
