"""Check the reported histories and count secondary decisions in cells.csv."""
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path

report = Path(__file__).resolve().parent
rankers = ('TS-all', 'SUB-200')
lengths = (10, 30, 60)
seeds = range(100, 120)
records = report / 'records.csv'


def check(condition, message):
    if not condition:
        raise ValueError(message)


deals = {}
ends = {}
with records.open(newline='') as f:
    for row in csv.DictReader(f):
        seed, length, end = map(int, (row['seed'], row['L'], row['E']))
        key = row['ranker'], seed, length
        check(key not in deals, f'Duplicate history {key}')
        check(100 <= end <= 160 and ends.setdefault(seed, end) == end, f'Invalid end {key}')
        n, s = int(row['deals']), Decimal(row['successes'])
        check(s.is_finite() and 0 <= s <= n and s == int(s), f'Invalid counts {key}')
        deals[key] = n
check(deals.keys() == set(product(rankers, seeds, lengths)), 'Expected 120 distinct histories')
# Preserve individual success counts as well as the reported summaries.
check(sha256(records.read_bytes()).hexdigest() ==
      'baa8f6a69447183d56323e7e513ed5203507d3aae1b569af9bb545eab84473da',
      'records.csv differs from the archived table')

samples = ('dense', '10', '30', '60')
grid = set(product((0.1, 0.25, 0.5, 0.75), (0, 25, 100, 400, 1600), (0, 10, 30, 100, 300, 1000)))
decisions = {key: {} for key in product(rankers, samples)}
with (report / 'cells.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        terms = tuple(float(row[k]) for k in ('refund', 'lock', 'discount'))
        if row['sample'] not in samples or terms != (0, 0, 1):
            continue
        subset = decisions[row['ranker'], row['sample']]
        cell = float(row['m']), int(row['B']), int(row['fee'])
        pair = row['known'], row['unannounced']
        check(cell not in subset and set(pair) <= {'S', 'I', 'N'}, f'Invalid decision {cell}')
        subset[cell] = pair

# Deal ranges, zero-deal states at L=10, states with at least L deals,
# then support (known, unannounced) in the dense sample and at each length.
expected = {
    'TS-all': ([(0, 15), (10, 40), (25, 125)], 5, 14, [(0, 0), (0, 0), (0, 10), (0, 9)]),
    'SUB-200': ([(77, 240), (384, 740), (835, 1489)], 0, 60, [(2, 7), (1, 2), (2, 5), (1, 2)]),
}
for ranker in rankers:
    counts = {length: [deals[ranker, seed, length] for seed in seeds] for length in lengths}
    ranges = [(min(ns), max(ns)) for ns in counts.values()]
    dense = sum(n >= length for length, ns in counts.items() for n in ns)
    support = []
    for sample in samples:
        subset = decisions[ranker, sample]
        check(subset.keys() == grid, f'Incomplete primary grid for {ranker} {sample}')
        support.append(tuple(column.count('S') for column in zip(*subset.values())))
    result = ranges, counts[10].count(0), dense, support
    check(result == expected[ranker], f'Unexpected results for {ranker}: {result}')
    print(ranker, 'deal ranges', ranges, 'zero at L=10', counts[10].count(0),
          'deals >= L', dense, 'support (known, unannounced)', dict(zip(samples, support)))
