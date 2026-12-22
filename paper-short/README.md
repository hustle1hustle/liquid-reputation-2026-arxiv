# Paper sources

"Liquid Reputation for a World of Agents: Newcomer Exploration, Revocation, and the Cost of Re-entry".

- `liquid-reputation-main.pdf`: the paper. `liquid-reputation-supp.pdf`: the technical report with additional experiments and protocols.
- Build: `sh build_supp.sh && sh build_main.sh && sh build_supp.sh` (the two documents cross-reference each other).
- Check the printed numbers: `python3 check_main_numbers.py` (textual consistency between the main manuscript and the longer source) and `python3 make_claims_index.py`.
- Machine-checked results: `../artifact/lean/`. Held-out outputs behind the abstract: `../artifact/heldout/`.
