import json
from datetime import date
from unittest import TestCase
from unittest.mock import patch

from campaign import calculate, view
from preflight import eligibility
from research_ledger import pack, recover
from research_results import compare, evaluate
from research_runner import request
from research_sources import approved_hashes, eligible, rights


class Research(TestCase):
    def test_scope(self):
        item = {
            "sha256": "a" * 64,
            "cloudTransferAllowed": False,
            "rights_origin": "project_default",
        }
        today = date.today()
        self.assertEqual(eligibility(item, "text", today), "UNKNOWN")
        decision = {
            "schema": 1,
            "source": item["sha256"],
            "basis": "official conditions",
            "version": 1,
            "expires": "2099-01-01",
            "operations": {
                "personal": "PERSONAL_USE",
                "cloud": "VERIFIED_ALLOWED",
                "timecodes": "VERIFIED_ALLOWED",
                "publication": "RESTRICTED",
            },
        }
        overlay = {item["sha256"]: decision}
        self.assertEqual(eligibility(item, "text", today, overlay), "READY")
        self.assertEqual(
            eligibility(dict(item, sha256="b" * 64), "audio", today, overlay), "UNKNOWN"
        )
        self.assertFalse(
            eligible(rights(item["sha256"], decision, today), ["publication"])
        )
        decision["expires"] = "2001-01-01"
        self.assertEqual(eligibility(item, "text", today, overlay), "UNKNOWN")

    def test_hash_needs_filename(self):
        doc = {
            "files": [
                {"name": "input.zip", "sha256": "a" * 64},
                {"name": "another.zip", "sha256": "b" * 64},
            ]
        }
        self.assertEqual(set(approved_hashes(doc, "input.zip")), {"a" * 64})

    def test_recover(self):
        class Store:
            dirs = {"03": 1}  # noqa: RUF012

            def listing(self, parent):
                return [{"name": n} for n in files]

            def read(self, area, name):
                return files[name]

        files = {
            "research-001-part-0001.json": json.dumps({"data": {"jobs": {}}}),
            "research-001-part-0002.json": pack(
                {"data": {"jobs": {"A01": {"status": "DONE"}}}}
            ),
            "research-002-result.json": pack({"jobs": {"A01": {"status": "BLOCKED"}}}),
        }
        jobs, attempts = recover(Store())
        self.assertEqual(jobs["A01"]["status"], "DONE")
        self.assertEqual(attempts["A01"], 2)

    def test_modes(self):
        with patch("research_runner.run", return_value="started") as f:
            self.assertEqual(calculate(None, None, None, "rev", "research"), "started")
            f.assert_called_once_with(None, "rev")
        self.assertEqual(len(request()["models"]), 11)
        self.assertEqual(
            view(
                {
                    "status": "READY",
                    "run": "id",
                    "seal": "v",
                    "adapters": {},
                    "attempts": {},
                    "real_done": 2,
                    "cu": 3,
                    "runtimes_opened": 1,
                    "next_trigger": "t",
                }
            )["cu"],
            3,
        )

    def test_outputs(self):
        jobs = {
            "T01": {
                "status": "DONE",
                "device": "cuda",
                "vectors": [[int(x % 4 == y) for y in range(4)] for x in range(12)],
            },
            "A03": {
                "status": "DONE",
                "tracks": {"en": {"links": {"0": 0}, "dtw": [[0, 10, 100, 0.9]]}},
            },
        }
        rows, proof = evaluate(jobs)
        self.assertEqual(len(rows), 22)
        self.assertEqual(rows["A03"]["status"], "PARTIAL")
        self.assertEqual(rows["T07"]["status"], "BLOCKED")
        self.assertIsNone(rows["T01"]["correct"])
        self.assertEqual(len(compare(proof["T01"])), 4)
        self.assertTrue(proof["M01"])
