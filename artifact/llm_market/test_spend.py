import unittest
from decimal import Decimal
from verify_spend import HERE, read, unique, verify


class Spend(unittest.TestCase):
    def setUp(self):
        self.data = read(HERE / "spend.json")
        self.conf = dict(stage="conf", stub=False, ledger_usd=Decimal("136.1321899000217"))

    def test_rounding(self):
        self.assertEqual(verify(self.data, self.conf), (Decimal("171.87"), Decimal("171.86")))

    def test_wrong_convention(self):
        self.data["reported_usd"] = "171.86"
        self.assertRaises(ValueError, verify, self.data, self.conf)

    def test_changed_reading_same_cents(self):
        self.data["ledger_usd"]["taste"] = "4.546857900000049"
        self.assertRaises(ValueError, verify, self.data, self.conf)

    def test_extra_pilot(self):
        self.data["rounded_usd"]["pilot"] = "1.00"
        self.assertRaises(ValueError, verify, self.data, self.conf)

    def test_duplicate(self):
        self.assertRaises(ValueError, unique, [("conf", 1), ("conf", 2)])

    def test_stub(self):
        self.conf["stub"] = True
        self.assertRaises(ValueError, verify, self.data, self.conf)

    def test_wrong_source_amount(self):
        self.conf["ledger_usd"] = Decimal("417.5159058")
        self.assertRaises(ValueError, verify, self.data, self.conf)


if __name__ == "__main__":
    unittest.main()
