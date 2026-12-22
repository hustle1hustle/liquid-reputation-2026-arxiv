"""Write eight development triplets to stdout from a supplied JSON, directory or ZIP."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

SOURCE = "7762f3d2814023624092d79acf9a85615c1f3b28d19b054b3c1d3b4a26f8f60f"
LIMIT = 300000

def read_source(path):
    if path.is_dir():
        matches = [path/p for p in ("joint/out/summary_joint.json", "out/summary_joint.json",
                                    "summary_joint.json") if (path/p).is_file()]
        if len(matches) != 1:
            raise ValueError("expected one summary_joint.json")
        path = matches[0]
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            members = [i for i in archive.infolist() if i.filename.split("/")[-1]=="summary_joint.json"]
            if len(members)!=1:
                raise ValueError("expected one summary_joint.json in ZIP")
            with archive.open(members[0]) as stream:
                raw = stream.read(LIMIT)
    else:
        with path.open("rb") as stream:
            raw = stream.read(LIMIT)
    if hashlib.sha256(raw).hexdigest()!=SOURCE:
        raise ValueError("joint source digest mismatch")
    return raw

def extract(path):
    # Keep the original decimal tokens through selection and formatting.
    j = json.loads(read_source(path), parse_float=str)["forest tau=2"]
    rules = ("off", "TS-all", "SUB-200")
    triples = {}
    for b in (0,1):
        for r in rules:
            key = f"R1=0 R2={b} R3={r}"
            triples[key] = j["cells_main"][key]["ring_share"]
    for r in rules[1:]:
        key = f"I23 [{r}] at R1=0"
        triples[key] = j["contrasts_main"]["ring_share"][key]["ci"]
    rows = [f'    {json.dumps(key)}: [{", ".join(map(str,values))}]'
            for key,values in triples.items()]
    return ('{\n  "source_sha256": "'+SOURCE+'",\n  "forest tau=2": {\n'+
            ',\n'.join(rows)+'\n  }\n}\n').encode("ascii")

if __name__=="__main__":
    sys.stdout.buffer.write(extract(Path(sys.argv[1])))
