"""Small aggregate fixtures for the baseline analysis. Run with python -B joint/test_joint_loader.py."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import analyze_joint as joint
else:
    import analyze_joint as joint


def run(**changes):
    row = dict(r1=0, r2=0, r3=2, ring=1, H=200, n_k=[10, 10], n_all=[20, 20],
               new_first_sel=[1, None], new_first_succ=[None, None], best_new_rank=[5],
               new_k=[1, 0], p_k=[5, 6], p_all=[10, 12], vstar_k=[8, 8],
               unseeded_honest_share_k=0, ring_k=[1, 0],
               ring_info=dict(persons=10, spend=[0, 0], honest_marked=0,
                              newcomers_marked=0, events=[]))
    return dict(row, **changes)


class JointLoaderTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        self.enterContext(patch.object(joint, "OUT", self.out))

    def write(self, suffix, *runs, **metadata):
        name = f"joint_s00_tau2{suffix}.json"
        (self.out / name).write_text(json.dumps(dict(seed=0, runs=runs, **metadata)))

    def test_run_a_does_not_change_baseline_table(self):
        self.write("_ext", run(), cset="ext")

        def table():
            view = joint.View(joint.load("forest", 2))
            return joint.section_cells(view, [("SUB", joint.K_(r3=2))], ["ring_share"],
                                       joint.np.random.default_rng(0), [], "baseline")

        baseline = table()
        self.assertEqual(baseline["SUB"]["ring_share"][0], 0.05)
        for delay in (0, 5, 20):
            self.write(f"_rA{delay}", run(rdelay=delay, ring_k=[2, 0]), cset=f"rA{delay}")
            with self.subTest(delay=delay):
                self.assertEqual(table(), baseline)

    def test_file_and_run_filters(self):
        for suffix in ("_rA0", "_rArd", "_d3gate", "_label1", "_H20", "_smoke", "0"):
            self.write(suffix, run())
        self.write("", run(), cset="rA0")
        self.write("_ext", run(rdelay=5), run(ranker="rd"), run(prior=0.7), run(s_sub=100),
                   run(cset="rA0"), run(tau=20), run(H=20))
        self.write("_fs", run(), rdelay=5)
        self.assertEqual(joint.load("forest", 2), {})

    def test_legacy_defaults_and_matching_repeats(self):
        old = run(r2=1, r3=1)
        old["ring_info"]["events"] = [{"t": 2}]
        extra = dict(old["ring_info"], events=[{"t": 2, "honest_ae_ge": {"0.05": 0}}],
                     honest_marked_ae=0, n_ae=5)
        self.write("", old, run(r3=0))
        self.write("_ext", run())
        self.write("_fs", run(seconds=1, fresh_inc_k=[3, 5]), dict(old, ring_info=dict(old["ring_info"], n_vol=0)),
                   run(att="zero_ww5"), cset="fs")
        self.write("_rec", dict(old, ring_info=extra, rdelay=0, seconds=2), cset="rec")
        self.write("_synth", run(ring_k=[3, 0]), cset="synth")
        data = joint.load("forest", 2)
        self.assertEqual(set(data), {joint.K_(), joint.K_(r2=1, r3=1), joint.K_(r3=2),
                                     joint.K_(r3=2, att="zero_ww5")})
        self.assertEqual(data[joint.K_(r3=2)][0]["ring_share"], 0.05)
        repeat = data[joint.K_(r2=1, r3=1)][0]
        self.assertEqual((repeat["n_ae"], repeat["n_vol"]), (5, 0))
        self.assertEqual(joint.load("synth", 2)[joint.K_(r3=2)][0]["ring_share"], 0.15)

    def test_conflicting_repeat(self):
        baseline = run()
        baseline["ring_info"]["spend"] = [1, 0]
        self.write("_ext", baseline)
        for change in (dict(ring_k=[0, 1]), dict(p_all=[0, 0]), dict(p_all=[12, 10]),
                       dict(n_all=[19, 21]), dict(n_k=[8, 12]), dict(p_k=[6, 5]),
                       dict(new_first_sel=[None, 1]), dict(new_k=[0, 1]), dict(vstar_k=[9, 7]),
                       dict(ring_info=dict(baseline["ring_info"], spend=[0, 1])),
                       dict(ring_info=dict(baseline["ring_info"], honest_marked=1))):
            self.write("_fs", dict(baseline, **change))
            with self.subTest(change=change):
                with self.assertRaises(ValueError) as error:
                    joint.load("forest", 2)
                for detail in ("seed=0", "standing", "_ext.json", "_fs.json"):
                    self.assertIn(detail, str(error.exception))


if __name__ == "__main__":
    unittest.main()
