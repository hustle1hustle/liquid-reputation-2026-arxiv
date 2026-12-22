#!/usr/bin/env python3
"""Market v2 task bank: short checkable tasks in six skills, truth computed by code. Deterministic in (skill, level, idx)."""
import datetime, random

SKILLS = ["arith", "table", "trace", "date", "count", "sortword"]
WORDS = ("amber birch cedar delta ember fjord grove harbor iris jade kelp lotus maple nectar onyx pearl quartz reef "
         "sable thorn umber violet willow xenon yarrow zinc basil clove dune elm fern gale heron ivy juniper koi lark "
         "moss nova opal pine quill rune sage tide urn vale wren yew zest alder brook coral drift").split()
SYSTEM = ("You are a careful solver. Work the task out, then end your reply with one final line of the form "
          "ANSWER: <value> and nothing after it.")


def _rng(skill, level, idx):
    return random.Random(f"v2|{skill}|{level}|{idx}")


def make(skill, level, idx):
    """Returns dict(id, skill, level, prompt, truth) with truth a string."""
    r = _rng(skill, level, idx)
    if skill == "arith":
        n = [3, 5, 8][level - 1]
        v = r.randint(11, 99)
        expr = str(v)
        for _ in range(n):
            op = r.choice(["+", "-", "*", "%"])
            if op == "*":
                k = r.randint(3, 19); v = v * k
            elif op == "+":
                k = r.randint(101, 999); v = v + k
            elif op == "-":
                k = r.randint(11, 499); v = v - k
            else:
                k = r.randint(7, 97); v = v % k
            expr = f"({expr} {'mod' if op == '%' else op} {k})"
        q = (f"Evaluate this integer expression. 'mod' is the remainder after division, always between 0 and the "
             f"divisor minus 1 (as in Python's % operator).\n{expr}")
        truth = str(v)
    elif skill == "table":
        n = [8, 14, 22][level - 1]
        regs, cats = ["north", "south", "east", "west"], ["A", "B", "C"]
        rows = [(i + 1, r.choice(regs), r.choice(cats), r.randint(10, 990), r.randint(1, 9)) for i in range(n)]
        rg, ct, thr = r.choice(regs), r.choice(cats), r.randint(3, 6)
        tot = sum(a * q_ for _, g, c, a, q_ in rows if (g == rg or c == ct) and q_ >= thr)
        tab = "\n".join(f"{i} | {g} | {c} | {a} | {q_}" for i, g, c, a, q_ in rows)
        q = (f"Table (id | region | class | price | qty):\n{tab}\n\nCompute the sum of price x qty over the rows where "
             f"(region is {rg} OR class is {ct}) AND qty >= {thr}.")
        truth = str(tot)
    elif skill == "trace":
        n = [5, 8, 12][level - 1]
        xs = [r.randint(1, 30) for _ in range(n)]
        a, b, m = r.randint(2, 5), r.randint(1, 9), r.randint(7, 13)
        acc, flag = r.randint(0, 9), 0
        acc0 = acc
        for x in xs:
            if (acc + x) % 2 == 0:
                acc = acc * a + x
                flag += 1
            else:
                acc = acc - x + b
            acc = acc % (m * 100)
        q = (f"Trace this program by hand and give the printed value.\n\nxs = {xs}\nacc = {acc0}\nflag = 0\n"
             f"for x in xs:\n    if (acc + x) % 2 == 0:\n        acc = acc * {a} + x\n        flag += 1\n    else:\n"
             f"        acc = acc - x + {b}\n    acc = acc % {m * 100}\nprint(acc * 10 + flag)\n\n"
             f"(% is Python's remainder, never negative for a positive divisor.)")
        truth = str(acc * 10 + flag)
    elif skill == "date":
        d0 = datetime.date(1990, 1, 1) + datetime.timedelta(days=r.randint(0, 20000))
        steps = [1, 2, 3][level - 1]
        d, parts = d0, []
        for _ in range(steps):
            k = r.randint(40, 900) * r.choice([1, -1])
            d = d + datetime.timedelta(days=k)
            parts.append(f"{abs(k)} days {'later' if k > 0 else 'earlier'}")
        q = (f"Start from the date {d0.isoformat()} (Gregorian calendar). Go " + ", then ".join(parts) +
             ". What is the resulting date? Answer in the form YYYY-MM-DD.")
        truth = d.isoformat()
    elif skill == "count":
        n = [30, 55, 90][level - 1]
        s = "".join(r.choice("abcde") for _ in range(n))
        c1, c2 = r.sample("abcde", 2)
        cnt = sum(1 for i in range(len(s) - 1) if s[i] == c1 and s[i + 1] == c2)
        q = (f"String: {s}\n\nCount how many times the letter '{c1}' is immediately followed by the letter '{c2}' "
             f"in this string.")
        truth = str(cnt)
    elif skill == "sortword":
        n = [8, 13, 20][level - 1]
        ws = r.sample(WORDS, n)
        k = r.randint(2, n - 1)
        key = sorted(ws, key=lambda w: (w[::-1]))
        q = (f"Words: {', '.join(ws)}\n\nReverse the letters of every word, sort the reversed words alphabetically, "
             f"and give the ORIGINAL (unreversed) word that ends up in position {k} (position 1 is first).")
        truth = key[k - 1]
    else:
        raise ValueError(skill)
    return {"id": f"{skill}-{level}-{idx}", "skill": skill, "level": level, "prompt": q, "truth": truth}


def parse(text):
    """Value after the last 'ANSWER:'; None when absent."""
    import re
    m = re.findall(r"ANSWER\s*[:=]\s*\**\s*([A-Za-z0-9\-]+)", text or "")
    return m[-1].strip().lower() if m else None


def correct(task, text):
    a = parse(text)
    return a is not None and a.lstrip("0").replace(",", "") == task["truth"].lower().lstrip("0") or (a == task["truth"].lower())


if __name__ == "__main__":
    for s in SKILLS:
        t = make(s, 2, 0)
        print(t["id"], "| truth", t["truth"], "\n", t["prompt"], "\n")
