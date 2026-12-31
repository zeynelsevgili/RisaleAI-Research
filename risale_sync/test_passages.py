import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import numpy as np

from research_input import passage
from research_results import evaluate_passages, passage_plan
from research_sources import budget_matches
from suite_catalog import ID


def fixture(lang):
    opts = {
        "edition": lang,
        "work": "w",
        "first": [10, 0],
        "last": [11, 1],
        "continuations": [[11, 0]],
    }
    rows = [
        {
            "paragraphId": f"{lang}:p{page}:b{block}",
            "page": page,
            "paragraph": block,
            "text": text,
            "sentences": [[0, len(text)]],
            "sectionId": "section",
        }
        for page, block, text in [
            (10, 0, "a😀"),
            (11, 0, "b."),
            (11, 1, "{note}"),
            (12, 0, "excluded"),
        ]
    ]
    return opts, rows


def source():
    sides = {}
    for lang in ("tr", "de", "en"):
        opts, rows = fixture(lang)
        sides[lang] = dict(passage(rows, opts, "section"), identity=lang)
    return {"archive": "v1", "sides": sides}


class Passages(unittest.TestCase):
    def test_end_and_utf16(self):
        side = source()["sides"]["de"]
        self.assertEqual(side["raw"], 3)
        self.assertEqual(len(side["notes"]), 1)
        (unit,) = side["units"]
        self.assertEqual(unit["text"], "a😀 b.")
        self.assertEqual(unit["parts"][0]["utf16"], [0, 3])
        self.assertEqual(unit["parts"][-1]["page"], 11)
        self.assertEqual(side["notes"][0]["parts"][0]["paragraph"], 1)

    def test_edition(self):
        s, rows = fixture("x")
        s["edition"] = "y"
        with self.assertRaises(ValueError):
            passage(rows, s, "section")

    def test_no_fallback(self):
        with self.assertRaises(ValueError):
            passage_plan({"sides": {}}, "a" * 40)
        data = source()
        del data["sides"]["en"]
        with patch("research_runner.speech", side_effect=AssertionError):
            req, jobs = passage_plan(data, "a" * 40)
            self.assertEqual(set(req["text"]), {"tr", "de"})
            self.assertEqual(len(req["models"]), 4)
            self.assertEqual(len({j["id"] for j in jobs.values()}), 8)
            self.assertEqual(
                evaluate_passages(data, "a" * 40, {"T01": {"status": "DONE"}}), {}
            )

    def test_binding(self):
        data = source()
        rev = "a" * 40
        req, jobs = passage_plan(data, rev)
        self.assertNotEqual(jobs, passage_plan(data, "b" * 40)[1])
        data["sides"]["de"]["identity"] = "changed"
        self.assertNotEqual(jobs, passage_plan(data, rev)[1])
        data = source()
        v = req["models"]["T01"]["vector_id"]
        rows = evaluate_passages(data, rev, {v: np.ones((3, 2))})
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["total"] == 1 for r in rows.values()))

    def test_limits(self):
        c = {
            "expires_at_utc": (datetime.now(UTC) + timedelta(days=1)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "cu_limit_total": 1,
            "runtime_seconds_total": 20,
            "accelerators": ["T4"],
        }
        doc = dict(c, campaign_id=ID, max_concurrent_runtimes=1)
        self.assertTrue(budget_matches(doc, c))
        self.assertFalse(budget_matches(dict(doc, maxConcurrentGpu=2), c))
        for k, v in [
            ("max_concurrent_runtimes", True),
            ("cu_limit_total", True),
            ("cu_limit_total", 0),
            ("runtime_seconds_total", -1),
            ("expires_at_utc", "2001-01-01T00:00:00Z"),
        ]:
            self.assertFalse(budget_matches({**doc, k: v}, {**c, k: v}))

    def test_private_report(self):
        from unittest.mock import Mock

        from research_report import passage_report

        store = Mock()
        saved = {}

        def write(area, name, content):
            saved[name] = content
            return name

        store.write.side_effect = write
        store.read.side_effect = lambda area, name: saved[name]
        data = source()
        rev = "a" * 40
        req, jobs = passage_plan(data, rev)
        v = req["models"]["T01"]["vector_id"]
        rows = evaluate_passages(data, rev, {v: np.ones((3, 2))})
        passage_report(
            store,
            "test",
            data,
            rows,
            jobs,
            {"confirmed": True, "seconds": 1, "charge": 0},
        )
        self.assertIn("review.csv", saved)
        self.assertIn("source_locations", saved["metrics.json"].decode())

    def test_rights_before_allocation(self):
        import hashlib
        import json
        import os

        from research_runner import run_passages

        expiry = (datetime.now(UTC) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        doc = {
            "campaign_id": ID,
            "budget_approved": True,
            "accelerators": ["T4"],
            "max_concurrent_runtimes": 1,
            "cu_limit_total": 1,
            "runtime_seconds_total": 90,
            "expires_at_utc": expiry,
            "allowed_operations": ["text_alignment", "private_metrics"],
            "start_requested": True,
            "release": False,
            "training": False,
            "stop_on_first_limit": True,
            "renew_automatically": False,
            "reset_on_resume": False,
            "allow_paid_topup": False,
        }
        raw = json.dumps(doc).encode()
        with (
            patch.dict(
                os.environ,
                RS_SHA=hashlib.sha256(raw).hexdigest(),
                RS_EXPIRY=expiry,
                RS_CU="1",
                RS_SECONDS="90",
            ),
            patch("research_input.read_passages", return_value=source()),
            patch("research_runner.colab") as auth,
            patch("research_runner.speech") as audio,
        ):
            with self.assertRaisesRegex(ValueError, "WAIT_RIGHTS"):
                run_passages(None, "a" * 40, b"", raw, {}, None)
            auth.assert_not_called()
            audio.assert_not_called()
