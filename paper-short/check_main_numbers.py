#!/usr/bin/env python3
"""Every number in the hand-written main-body and appendix files must occur verbatim in the long text (sections/*.tex, and the named-limits rows)
Prints the numbers that do not, with their file and line."""
import re, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
norm = lambda s: s.replace("{,}", ",")
src = norm("\n".join(open(f).read() for f in glob.glob(os.path.join(HERE, "sections", "*.tex")))
           + open(os.path.join(HERE, "sections-app", "_limits_rows.tex")).read())
NUM = re.compile(r"(?<![\w.\\])[-+]?\d[\d,]*\.?\d*")
miss = []
FILES = [os.path.join("sections-main", f + ".tex") for f in
         ["abstract", "intro", "model", "benchmark", "results", "theory", "econ", "openproblem", "conclusion", "b1audit", "findings_table"]]
FILES += [os.path.join("sections-app", f + ".tex") for f in
          ["a_benchmark", "b_interface", "c_data", "d_results", "e_theory", "f_model", "v_appendix", "limits_table"]]
for f in FILES:
    for n, line in enumerate(open(os.path.join(HERE, f)), 1):
        if line.lstrip().startswith("%"):
            continue
        line = norm(re.sub(r"\\(label|ref|input|cite[pt]?|citep|citet|eqref)\{[^}]*\}", "", line))
        for m in NUM.finditer(line):
            v = m.group(0).rstrip(",.").lstrip("+")
            if v.lstrip("-") in ("0", "1", "2", "3", "4", "5", "6", "10", "20") or not v:
                continue
            a = v.lstrip("-")
            if not re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", src):
                miss.append((f, n, v))
for f, n, v in miss:
    print(f"{f}:{n}: {v}")
print(len(miss), "numbers not found verbatim")
