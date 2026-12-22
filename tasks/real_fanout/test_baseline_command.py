"""Check baseline recipes without loading REP Web records."""
import json
import shlex
import unittest

if __package__:
    from . import baseline
else:
    import baseline


class BaselineCommandTest(unittest.TestCase):
    def replay(self, command):
        argv = shlex.split(command)
        self.assertEqual(argv[:2], ["python", "tasks/real_fanout/baseline.py"])
        return baseline.parse_args(argv[2:])

    def test_default_and_explicit_cutoffs(self):
        dates = ["2026-W38", "2026-W39", "2026-W40"]
        args = baseline.parse_args(["--att", "private data"])
        recipe = baseline.command(args)
        explicit = baseline.parse_args(["--att", "private data", "--T", *dates, "--seeds", "10"])
        self.assertEqual(recipe, baseline.command(explicit))
        self.assertNotIn("private", recipe)
        replay = self.replay(recipe)
        self.assertEqual(replay.T, dates)
        self.assertEqual(replay.att, "/path/to/att_asof_dir")
        self.assertIsNone(replay.path)
        self.assertIsNone(replay.labels)

    def test_separate_labels_and_custom_output(self):
        args = baseline.parse_args(["--path", "private forest", "--att", "private awards",
                                    "--labels", "private labels", "--out", "private report.json",
                                    "--outcome", "new_award", "--T", "2026-W40", "--seeds", "3"])
        recipe = baseline.command(args)
        self.assertNotIn("private", recipe)
        replay = self.replay(recipe)
        self.assertEqual((replay.path, replay.att, replay.labels, replay.out),
                         ("/path/to/rep_web", "/path/to/att_asof_dir", "/path/to/labels_dir", "/path/to/output.json"))
        self.assertEqual((replay.T, replay.seeds, replay.outcome), (args.T, args.seeds, args.outcome))

    def test_released_cohorts(self):
        for name in ("results.json", "results_snapshot_att.json", "results_dated_snapshot_att.json",
                     "results_confound_check.json", "results_new_award.json", "results_new_award_onchain_trading.json"):
            with self.subTest(name=name):
                result = json.loads((baseline.HERE / name).read_text())
                a = self.replay(result["command"])
                self.assertEqual(baseline.command(a), result["command"])
                self.assertEqual(a.T, list(result["cutoffs"]))
                self.assertEqual(bool(a.att), result["engagement"] != "not used")
                self.assertEqual(not a.att or a.att_snapshot, result["attested_profile"].startswith("export snapshot"))
                for cutoff in result["cutoffs"].values():
                    setup = cutoff["setup"]
                    self.assertEqual(not a.att or a.all_users, setup["population"] == "all present at T")
                    self.assertEqual(a.outcome, setup.get("outcome", "invites"))
                    self.assertEqual(a.seeds, setup["seeds"])
                default = baseline.OUT_NAME[a.outcome] or ("results.json" if a.att else "results_snapshot_att.json")
                self.assertEqual(a.out or default, name)


if __name__ == "__main__":
    unittest.main()
