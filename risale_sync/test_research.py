import unittest
from unittest.mock import patch

from research_input import speech
from research_ledger import balance
from research_runner import check_job, request


class Tests(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(set(speech()), {"tr", "de", "en"})
        self.assertEqual(len(request()["models"]), 11)

    def test_claim(self):
        class Memory:
            dirs = {"03": "x"}

            def listing(self, p):
                return [{"name": "research-001.json"}]

        with (
            patch("research_ledger.read_json", side_effect=[{"owner": "a"}, None]),
            self.assertRaises(ValueError),
        ):
            balance(Memory())
        with patch(
            "research_ledger.read_json",
            side_effect=[
                {"owner": "a"},
                dict(confirmed=True, charge=0.1, seconds=10, owner="a"),
            ],
        ):
            self.assertEqual(balance(Memory())[:3], (2, 0.1, 10))

    def test_budget(self):
        from research_runner import directive

        with patch.dict(
            "os.environ",
            dict(RS_SECONDS="12", RS_CU="1", RS_EXPIRY="2099-01-01T00:00:00Z"),
        ):
            c = directive("b" * 40)
            check_job(c, "b" * 40, 0, 0)
            for x, y in [(1, 0), (0, 12)]:
                with self.assertRaises(ValueError):
                    check_job(c, "b" * 40, x, y)
