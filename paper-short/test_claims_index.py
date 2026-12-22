"""Exercise the two manuscript inputs with small TeX and auxiliary file fixtures."""
import unittest
from pathlib import Path
from unittest.mock import patch

import make_claims_index as index


class ClaimsIndexTest(unittest.TestCase):
    def test_main_only_and_shared_statements(self):
        files = {
            "liquid-reputation-supp.tex": r"\input{sections/freshstart}",
            "liquid-reputation-main.tex": r"""\input{sections-main/theory}
\input{sections/freshstart}""",
            "sections/app_proofs.tex": "",
            "sections/freshstart.tex": r"\begin{proposition}[A sufficient price]\label{prop:freshstart}",
            "sections-main/theory.tex": r"""\begin{definition}[Exposure and exposure bound]\label{def:m-credit}
\begin{proposition}[A sufficient price; Proposition~\xref{prop:freshstart}]\label{prop:m-freshstart}""",
            "liquid-reputation-supp.aux": r"\newlabel{prop:freshstart}{{S14.3}{109}}",
            "liquid-reputation-main.aux": r"""\newlabel{def:m-credit}{{5.1}{16}}
\newlabel{prop:m-freshstart}{{5.2}{16}}
\newlabel{prop:freshstart}{{D.1}{55}}""",
        }

        def read(path, **kwargs):
            return files[path.relative_to(index.HERE).as_posix()]

        with patch.object(Path, "read_text", read), patch.object(Path, "write_text") as write:
            index.main()
        output = write.call_args.args[0]
        self.assertEqual(output.count("| `prop:freshstart` |"), 1)
        self.assertIn("| Proposition D.1 | A sufficient price |", output)
        self.assertIn("| Definition 5.1 | Exposure and exposure bound | `def:m-credit` |  | 16 |", output)
        self.assertIn("| Proposition 5.2 | A sufficient price; Proposition D.1 | `prop:m-freshstart` |  | 16 |", output)


if __name__ == "__main__":
    unittest.main()
