"""Standard library checks for the proposed rep-synth annotation, no profile access."""
import unittest
from pathlib import Path
import runpy
import sys
import json
from unittest.mock import MagicMock, patch

with patch.dict(sys.modules, pandas=MagicMock()):
    build = runpy.run_path(str(Path(__file__).parent/'build_synthetic.py'))
meta = dict(n=10000, seed="0x524550000001")


class Origin(unittest.TestCase):
    def test_generator_annotation(self):
        # Exercise the actual generator against zero-filled stub inputs. Capture
        # only column writes and metadata. No pandas, parquet or file I/O.
        zeros = [0]*10000
        users = {name:zeros for name in (*build["TIER_COLS"], "arch", "city",
                                         "invite", "room1", "room2")}
        data = dict(meta=meta,users=users,archetypes=["fixture"],cities=["fixture"],
                    scenes=[],extra_names=[],reps=[],ladders=[])
        frames=[]
        def frame(rows):
            x=MagicMock()
            x.__len__.return_value=len(rows)
            x.__getitem__.return_value.tolist.return_value=list(range(len(rows)))
            x.__getitem__.return_value.nunique.return_value=0
            x.__getitem__.return_value.value_counts.return_value.items.return_value=[]
            x.drop_duplicates.return_value=x
            frames.append(x)
            return x
        pd=MagicMock()
        pd.DataFrame.side_effect=frame
        with patch.dict(sys.modules,pandas=pd), patch.dict(build["main"].__globals__,pd=pd), \
                patch.object(Path,"read_text",return_value=json.dumps(data)), \
                patch.object(Path,"write_text") as output, patch("builtins.print"):
            build["main"]()
        columns=[dict(c.args for c in x.__setitem__.call_args_list) for x in frames]
        self.assertIn("profile_origin",columns[0].keys())
        self.assertEqual(columns[0]["profile_origin"], ["synthetic"] * 10000)
        self.assertEqual(columns[1:], [{"synthetic":True},{"synthetic":True}])
        generated = json.loads(output.call_args.args[0])
        released = json.loads((build["HERE"] / "meta.json").read_text())
        self.assertEqual(generated["source"], released["source"])
        self.assertEqual(generated["provenance"]["graph"], "simulated")

    def test_exact_release(self):
        labels, provenance = build["profile_provenance"](range(10000), meta)
        self.assertEqual(labels, ["synthetic"] * 10000)
        self.assertEqual(provenance, {
            "graph": "simulated", "profile_column": "profile_origin",
            "author_based_node_ids": [],
            "profiles": {"author_based": 0, "synthetic": 10000},
        })

    def test_released_annotations(self):
        _, expected = build["profile_provenance"](range(10000), meta)
        legacy = json.loads((build["HERE"] / "legacy-provenance.json").read_text())
        self.assertEqual(legacy["provenance"], expected)
        self.assertEqual(legacy["other_profile_origin"], "synthetic")
        source = json.loads((build["HERE"] / "meta.json").read_text())["source"]
        self.assertIn("All 10,000 profiles are synthetic", source)
        artifact = build["REPO"] / "artifact"
        for filename in ("graph_export.json", "substrate.json"):
            note = json.loads((artifact / "graph" / filename).read_text())["meta"]["note"]
            self.assertIn("All 10,000 profiles are synthetic", note)
        for filename in ("viewer.html", "tools/viewer.template.html"):
            page = (artifact / filename).read_text()
            self.assertIn("10,000 synthetic profiles", page)
            self.assertNotIn("one author", page)

    def test_reordered_ids(self):
        labels, _ = build["profile_provenance"](reversed(range(10000)), meta)
        self.assertEqual(labels[-1], "synthetic")
        self.assertEqual(labels.count("synthetic"), 10000)

    def test_reject_foreign_release(self):
        for other in (dict(meta,n=9999),dict(meta,seed="unknown"),{}):
            with self.assertRaises(ValueError):
                build["profile_provenance"](range(10000),other)

    def test_reject_invalid_ids(self):
        for ids in (range(9999), range(1,10001), [1,*range(1,10000)],
                    [False,*range(1,10000)],["0",*range(1,10000)]):
            with self.assertRaises(ValueError):
                build["profile_provenance"](ids,meta)


if __name__ == "__main__":
    unittest.main()
