"""Write the toy regression fixture from the current code (run once BEFORE the Run A edits, 2026-12-04).

    python -B make_toy_fixture.py      -> toy_fixture_pre_runA.json
SYNTHETIC toy world (test_joint.toy_world), no data. test_joint.test_regression_toy compares run_condition outputs
under default flags against this file exactly.
"""
import json, os
import test_joint as tj
import joint_sim as js

CONDS = [(0, 0, 0, 0), (0, 1, 1, 0), (0, 1, 2, 0), (1, 1, 1, 2), (0, 0, 1, 2), (0, 1, 0, 2)]


def fingerprint():
    out = []
    for seed in (0, 1):
        b = tj.base(seed)
        b.draw_subsets()
        for r1, r2, r3, tau in CONDS:
            o = js.run_condition(b, r1, r2, r3, tau, 15)
            out.append(json.loads(json.dumps(o, default=float)))
    return out


if __name__ == "__main__":
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_fixture_pre_runA.json")
    json.dump(fingerprint(), open(p, "w"), default=float)
    print("wrote", p)
