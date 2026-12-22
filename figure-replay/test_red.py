"""Check that changing one aggregate in panel A trips the pixel comparison."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from plot_q3 import draw
from run import ROOT, compare


class ReplayTest(unittest.TestCase):
    def test_changed_share(self):
        cache = Path.cwd() / ".cache"
        cache.mkdir(exist_ok=True)
        os.environ.update(MPLCONFIGDIR=str(cache / "mpl"), XDG_CACHE_HOME=str(cache),
                          TMPDIR=str(cache))
        data = json.loads((ROOT / "q3.json").read_bytes())
        with TemporaryDirectory(dir=cache) as tmp:
            clean = Path(tmp) / "clean.pdf"
            candidate = Path(tmp) / "candidate.pdf"
            draw(data, clean)
            draw(data, candidate)
            self.assertTrue(compare(clean, candidate))
            share = data["forest"]["standing"]["share"]
            self.assertEqual(share[0], 0)
            share[0] = 0.9
            draw(data, candidate)
            self.assertFalse(compare(clean, candidate))


if __name__ == "__main__":
    unittest.main()
