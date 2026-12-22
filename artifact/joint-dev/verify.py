"""Offline release verification and negative tests. Optional Run C cross-check."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

DIGEST = "eefcdfc430affa337f42ecff7fdd68f55d5f210633b034b57e8896fd28257a82"
SOURCE = "7762f3d2814023624092d79acf9a85615c1f3b28d19b054b3c1d3b4a26f8f60f"
RUN_C = "fec440682567f6c24c0f5a6df346d3ff045ff6136a5a4b25a7b8967906482f75"
EXPECTED = {
    "R1=0 R2=0 R3=off": "2.2 1.7 2.8",
    "R1=0 R2=0 R3=TS-all": "0.8 0.5 1.2",
    "R1=0 R2=0 R3=SUB-200": "4.4 3.5 5.3",
    "R1=0 R2=1 R3=off": "2.2 1.6 2.7",
    "R1=0 R2=1 R3=TS-all": "10.3 7.0 13.7",
    "R1=0 R2=1 R3=SUB-200": "20.8 16.5 25.1",
    "I23 [TS-all] at R1=0": "9.5 6.2 12.9",
    "I23 [SUB-200] at R1=0": "16.5 12.4 20.2",
}

def check(ok):
    if not ok:
        raise ValueError("unexpected aggregate or digest")

def display(values):
    return " ".join(f"{100*x:.1f}" for x in values)

def verify(raw):
    data=json.loads(raw,parse_float=Decimal)
    check(set(data)=={"source_sha256","forest tau=2"} and data["source_sha256"]==SOURCE)
    rows=data["forest tau=2"]
    check(rows.keys()==EXPECTED.keys())
    for k,v in rows.items():
        check(len(v)==3 and all(type(x)==Decimal for x in v))
        check(v[1]<=v[0]<=v[2] and display(v)==EXPECTED[k])
    for r in ("TS-all","SUB-200"):
        def gain(b):
            return rows[f"R1=0 R2={b} R3={r}"][0]-rows[f"R1=0 R2={b} R3=off"][0]
        check(abs(gain(1)-gain(0)-rows[f"I23 [{r}] at R1=0"][0])<Decimal("1e-15"))
    check(hashlib.sha256(raw).hexdigest()==DIGEST)
    return rows

def compare_c(raw,rows):
    check(hashlib.sha256(raw).hexdigest()==RUN_C)
    source=json.loads(raw,parse_float=Decimal)
    different=set()
    for k,v in rows.items():
        name=(f"tau2 cell {k[5:]} (level) ring_share" if k.startswith("R1=")
              else f"tau2 I23 {k.split('[')[1].split(']')[0]} ring_share")
        other=source[name]["dev"]
        check(abs(other[0]-v[0])<Decimal("1e-15"))
        if display(other)!=display(v):
            different.add(k)
    check(different=={"R1=0 R2=0 R3=TS-all","R1=0 R2=1 R3=SUB-200",
                      "I23 [TS-all] at R1=0","I23 [SUB-200] at R1=0"})

if __name__=="__main__":
    raw=Path(__file__).with_name("joint-dev.json").read_bytes()
    rows=verify(raw)
    for before,after in [(b"16513609819017602",b"1631030356892565"),
                         (b"012292699158899602",b"012675043180943956"),
                         (b"R1=0 R2=0 R3=off",b"wrong-key"),
                         (b"022344669044967284",b"022344669044967285"),
                         (SOURCE.encode(),RUN_C.encode())]:
        check(raw.count(before)==1)
        try:
            verify(raw.replace(before,after))
        except ValueError:
            continue
        raise RuntimeError("mutation accepted")
    print("PASS 8 development triplets, 2 interaction identities, 5 mutations rejected")
    if len(sys.argv)>1:
        compare_c(Path(sys.argv[1]).read_bytes(),rows)
        print("PASS Run C comparison, 8 matching means and 4 differing displayed intervals")
