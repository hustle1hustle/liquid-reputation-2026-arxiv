"""Check the published small-market reconciliation offline."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal,
                      object_pairs_hook=unique)


def verify(record, conf):
    if (conf["stage"] != "conf" or conf["stub"] is not False
            or conf["ledger_usd"] != Decimal("136.1321899000217")):
        raise ValueError("unexpected confirmatory source")
    # Freeze the two additional published readings against transcription drift.
    amounts = {"conf": conf["ledger_usd"], "taste": Decimal("4.546857900000048"),
               "lockin": Decimal("31.185656800000253")}

    def cents(value):
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    rounded = {k: cents(v) for k, v in amounts.items()}
    total = sum(amounts.values())
    reported = sum(rounded.values())
    expected = {
        "ledger_usd": {k: str(v) for k, v in amounts.items()},
        "rounded_usd": {k: str(v) for k, v in rounded.items()},
        "reported_usd": str(reported),
        "sum_before_rounding_usd": str(total),
        "rounded_once_usd": str(cents(total)),
    }
    if record != expected or reported != Decimal("171.87"):
        raise ValueError("spend reconciliation mismatch")
    return reported, cents(total)


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "results_conf.json"
    if len(sys.argv) > 2:
        sys.exit("usage: python3 -B verify_spend.py [results_conf.json]")
    try:
        shown, once = verify(read(HERE / "spend.json"), read(source))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as error:
        sys.exit(f"FAIL {error}")
    print(f"PASS sum of rounded amounts USD {shown}, rounded once USD {once}")
