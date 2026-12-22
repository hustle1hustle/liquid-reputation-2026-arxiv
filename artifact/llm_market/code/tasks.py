"""Synthetic task generator: three data domains (skills), conditional totals, ground truth by code."""
import hashlib, random, re

DOMAINS = [
    dict(name="shipments", row="shipment", a=("carrier", ["Aster", "Borea", "Calix", "Dyna", "Elmo", "Fenn", "Garo", "Hale"]),
         b=("port", ["Kotor", "Lagos", "Malmo", "Natal", "Osaka", "Perth"]), v="crates"),
    dict(name="assays", row="assay", a=("lab", ["Iris", "Juno", "Kepler", "Lyra", "Mira", "Nova", "Orion", "Pavo"]),
         b=("reagent", ["amber", "basalt", "cobalt", "dune", "ember", "flint"]), v="samples"),
    dict(name="parts", row="order", a=("supplier", ["Quill", "Rook", "Sable", "Tarn", "Umber", "Vesper", "Wren", "Yarrow"]),
         b=("depot", ["north", "south", "east", "west", "central", "harbor"]), v="units"),
]
K = len(DOMAINS)


def h01(*parts):
    d = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(d, "big") / 2 ** 64


def make_table(seed, k, n_rows):
    rng = random.Random(f"{seed}|table|{k}|{n_rows}")
    d = DOMAINS[k]
    return [(i + 1, rng.choice(d["a"][1]), rng.choice(d["b"][1]), rng.randint(11, 98)) for i in range(n_rows)]


def table_text(rows, k):
    d = DOMAINS[k]
    head = f"id,{d['a'][0]},{d['b'][0]},{d['v']}"
    return head + "\n" + "\n".join(f"{i},{a},{b},{v}" for i, a, b, v in rows)


def digest_text(rows, k):
    """The specialist's prepared index: totals per (a, b) cell and per a and per b."""
    d = DOMAINS[k]
    A, B = d["a"][1], d["b"][1]
    cell = {(a, b): 0 for a in A for b in B}
    for _, a, b, v in rows:
        cell[(a, b)] += v
    lines = [f"Index of total {d['v']} (all {len(rows)} {d['row']} rows already summed)."]
    for a in A:
        parts = ", ".join(f"{b} {cell[(a, b)]}" for b in B)
        lines.append(f"{d['a'][0]} {a}: {parts}; ALL {d['b'][0]}s {sum(cell[(a, b)] for b in B)}")
    lines.append("Totals per " + d["b"][0] + ": " + ", ".join(f"{b} {sum(cell[(a, b)] for a in A)}" for b in B))
    return "\n".join(lines)


def make_task(seed, k, tid, rows):
    """tid: any unique label. Returns dict(q, truth, qid)."""
    d = DOMAINS[k]
    rng = random.Random(f"{seed}|task|{k}|{tid}")
    A, B = d["a"][1], d["b"][1]
    u = rng.random()
    if u < 0.4:
        a = rng.choice(A)
        truth = sum(v for _, x, _, v in rows if x == a)
        q = f"What is the total {d['v']} over all {d['row']} rows with {d['a'][0]} = {a}?"
        qid = f"a:{a}"
    elif u < 0.6:
        b = rng.choice(B)
        truth = sum(v for _, _, y, v in rows if y == b)
        q = f"What is the total {d['v']} over all {d['row']} rows with {d['b'][0]} = {b}?"
        qid = f"b:{b}"
    else:
        a = rng.choice(A)
        b1, b2 = sorted(rng.sample(B, 2))
        truth = sum(v for _, x, y, v in rows if x == a and y in (b1, b2))
        q = (f"What is the total {d['v']} over all {d['row']} rows with {d['a'][0]} = {a} "
             f"and {d['b'][0]} = {b1} or {b2}?")
        qid = f"ab:{a}:{b1}:{b2}"
    return {"q": q, "truth": truth, "qid": qid}


def parse_answer(txt):
    m = re.findall(r'"answer"\s*:\s*"?(-?\d[\d,]*)', txt)
    if m:
        return int(m[-1].replace(",", ""))
    m = re.findall(r"-?\d[\d,]*", txt)
    if m:
        try:
            return int(m[-1].replace(",", ""))
        except Exception:
            return None
    return None


SYS_WORK = ("You answer a data question exactly. Work it out, then end your reply with one line of JSON: "
            '{"answer": <integer>}')


def work_prompt(kind, rows, k, task, frac):
    """kind: digest | full | trunc. Returns (system, user)."""
    d = DOMAINS[k]
    if kind == "digest":
        ctx = digest_text(rows, k)
    elif kind == "full":
        ctx = f"The complete {d['name']} table ({len(rows)} rows):\n" + table_text(rows, k)
    else:
        n = max(5, int(len(rows) * frac))
        ctx = f"The complete {d['name']} table ({n} rows):\n" + table_text(rows[:n], k)
    return SYS_WORK, ctx + "\n\nQuestion: " + task["q"]
