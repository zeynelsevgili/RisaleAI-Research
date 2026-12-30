import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from baslat import HERE
from campaign import calculate, keys, restore, utc
from olcum import timing
from otonom import lock
from preflight import scan
from suite_audio import forced, merge, process_windows, validate_range, windows
from suite_catalog import (
    catalog,
    closed,
    digest,
    gate,
    improve,
    next_trial,
    select,
    validate,
)
from suite_examples import examples, fixtures
from suite_metrics import (
    audio_scores,
    joint_scores,
    paired_interval,
    separation,
    technical,
)
from suite_panels import Playback, active, package, resolve, seek
from suite_report import artifacts
from suite_store import ClientV1, bind, retry_delay
from suite_text import align, coordinates, evaluate, grouped, route


class Memory:
    def __init__(self):
        self.items = {}
        self.dirs = {"03": "03"}

    def listing(self, area):
        return [{"name": k} for k in self.items]

    def read(self, area, name):
        return self.items.get(name)

    def write(self, area, name, data):
        self.items[name] = data


class Campaign(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(
            set(catalog()),
            {
                f"{a}{i:02}"
                for a, n in zip("TAM", [8, 8, 6], strict=True)
                for i in range(1, n + 1)
            },
        )
        self.assertEqual(len(set(keys().values())), 22)
        for row in catalog().values():
            self.assertTrue(
                all(
                    row[k]
                    for k in (
                        "method",
                        "dependencies",
                        "data",
                        "decision",
                        "reason",
                        "status",
                    )
                )
            )

    def test_reverse_split(self):
        x = np.eye(4, dtype="f")
        y = np.vstack([x[0], x[1], x[2], x[3]])
        x = np.stack([x[0], (x[1] + x[2]) / 2**0.5, x[3]])
        spec = catalog()["T02"] | {"threshold": 0.8}
        self.assertIn(([1], [1, 2]), grouped(x, y, spec))
        self.assertIn(([1, 2], [1]), grouped(y, x, spec))
        self.assertEqual(grouped(x, y[:0], spec)[0], ([0], []))

    def test_reject_edition(self):
        a, b, _ = fixtures()
        with self.assertRaises(ValueError):
            align(a, b | {"work": "other"}, catalog()["T01"], {}, None)

    def test_characters(self):
        for s in ("İı", "بِسْمِ", "a\u0301", "📗\nİ", "dipnot¹", "اَلْـ", "eski\u00adimlâ"):
            chars, spans = coordinates(s)
            self.assertEqual(len(chars), len(spans))
            for i, j in spans:
                self.assertTrue(
                    s.encode("utf-16-le")[i * 2 : j * 2].decode("utf-16-le")
                )

    def test_blind(self):
        actual = examples()
        with self.assertRaises(ValueError):
            technical(actual, "invalid")
        r = evaluate({1: [2], 4: [3]}, {1: [[2, 3]], 2: [[4]], 3: None, 4: []})
        self.assertEqual(
            [
                r[k]
                for k in [
                    "partial",
                    "wrong",
                    "blank",
                    "missing_reference",
                    "false_link",
                ]
            ],
            [1] * 5,
        )

    def test_pivot(self):
        self.assertEqual(route("U", [0, 1], [2], {2: [1, 0]}), [])
        self.assertEqual(route("T", [], [0, 1], {0: [1]}), [])
        self.assertIsNone(route("T", [], [], {}, False))
        self.assertEqual(resolve(catalog()["M03"], {}, "tr", "en")[0], "NOT_APPLICABLE")
        paths = {"sentence": ([], [], {}, True), "paragraph": ([3], [], {}, True)}
        self.assertEqual(
            resolve(catalog()["M02"], paths, "en", "de"), ("paragraph", [3])
        )

    def test_boundaries(self):
        row = {"start_ms": 120, "end_ms": 530, "word_id": 0}
        self.assertEqual(
            [bool(active([row], t)) for t in [119, 120, 529, 530]],
            [False, True, True, False],
        )
        self.assertIsNone(seek(0, [row, row], {0: [0]}))

    def test_clock(self):
        p = Playback()
        i = p.change()
        p.update(i, [2])
        p.change(True)
        self.assertEqual(p.update(i, [3]), [2])
        self.assertEqual(p.update(p.epoch, [4]), [2])
        self.assertEqual(p.update(p.change(), []), [2])
        self.assertEqual(p.update(p.epoch, [5]), [5])

    def test_overlap(self):
        a = {
            "start_ms": 56000,
            "end_ms": 57000,
            "word_id": 1,
            "record_digest": "x",
            "confidence": 0.8,
        }
        b = a | {"start_ms": 57000, "end_ms": 58000}
        items = merge([(0, 60000, [a]), (55000, 61000, [a, b])])
        self.assertEqual(len(items), 2)
        self.assertNotEqual(items[0]["occurrence_id"], items[1]["occurrence_id"])
        with self.assertRaises(ValueError):
            merge([(0, 500, [a])])
        self.assertEqual(list(windows(61000)), [(0, 60000), (55000, 61000)])

    def test_frame_alignment(self):
        with self.assertRaises(ValueError):
            forced(np.eye(2), [1, 1], True)

    def test_window_resume(self):
        record = {"duration_ms": 110000}
        db = {}
        calls = []

        def compute(a, b):
            calls.append(a)
            if len(calls) == 2:
                raise TimeoutError()
            return []

        with self.assertRaises(TimeoutError):
            process_windows(record, compute, db.get, db.__setitem__)
        self.assertEqual(process_windows(record, compute, db.get, db.__setitem__), [])
        self.assertEqual(calls, [0, 55000, 55000])

    def test_range(self):
        validate_range(206, "bytes 2-4/5", 2, 4, 5, '"a"', '"a"', 3)
        for code, size, tag in [(200, 3, '"a"'), (206, 2, '"a"'), (206, 3, '"b"')]:
            with self.assertRaises(ValueError):
                validate_range(code, "bytes 2-4/5", 2, 4, 5, tag, '"a"', size)

    def test_metrics(self):
        self.assertEqual(
            joint_scores([(True, False), (True, True), (True, True), (False, True)])[
                "joint_accuracy"
            ],
            0.5,
        )
        self.assertEqual(timing([0] * 4, [20, 240, 300, None])["within_all"], 0.5)
        self.assertIsNone(audio_scores([], [])["end_ms"]["p95_abs_ms"])
        self.assertIsNone(paired_interval([1, 2]))
        with self.assertRaises(ValueError):
            separation({"dev": ["a"], "holdout": ["a"]})

    def test_safety(self):
        self.assertEqual(gate(closed()), "WAIT_RIGHTS")
        for d in [
            {"cu_limit_total": 1},
            {"release": True},
            {"url": "invalid"},
            {"schema": True},
        ]:
            with self.assertRaises(ValueError):
                validate(closed() | d)
        c = closed() | {
            "mode": "research",
            "approved_code_revision": "a" * 40,
            "expires_at_utc": "2000-01-01T00:00:00Z",
            "allowed_input_ids": ["x"],
            "allowed_operations": ["alignment"],
            "accelerators": ["T4"],
        }
        args = {
            "trusted": True,
            "revision": "a" * 40,
            "inputs": ["x"],
            "operations": ["alignment"],
            "hardware": "T4",
            "exclusive": True,
            "spent": 0,
            "seconds": 0,
        }
        self.assertEqual(gate(c, **args), "WAIT_RIGHTS")
        c["expires_at_utc"] = "2099-01-01T00:00:00Z"
        self.assertEqual(gate(c, **args), "WAIT_BUDGET")
        self.assertEqual(gate(c, **args, uncertain=True), "WAIT_CAPABILITY")

    def test_no_wrong_account(self):
        class Fake:
            def account(self):
                return "mismatch"

        with (
            patch.dict(
                "os.environ", {"RISALE_SYNC_FOLDER": "mock-data", "SUITE_PIN": "x"}
            ),
            self.assertRaises(ValueError),
        ):
            bind(Fake())

    def test_race(self):
        with tempfile.TemporaryDirectory() as d, lock(Path(d)):
            r = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from otonom import lock;from pathlib import Path;import sys\nwith lock(Path(sys.argv[1])):pass",
                    d,
                ],
                cwd=HERE,
                capture_output=True,
                check=False,
            )
            self.assertIn(b"BUSY", r.stderr)

    def test_retry(self):
        self.assertEqual(retry_delay("8", 0), 8)
        with (
            patch("suite_store.requests.request") as req,
            patch("suite_store.time.sleep"),
        ):
            req.return_value.status_code = 429
            req.return_value.headers = {}
            with self.assertRaises(RuntimeError):
                ClientV1({}).call("GET", "x", {})
            self.assertEqual(req.call_count, 3)
            with self.assertRaises(RuntimeError):
                ClientV1({}).call("POST", "x", {})
            self.assertEqual(req.call_count, 4)

    def test_interruption(self):
        db = Memory()
        ids = keys()
        with (
            patch.object(
                db,
                "write",
                side_effect=lambda a, n, b: (
                    db.items.update({n: b}),
                    (_ for _ in ()).throw(ConnectionError()),
                ),
            ),
            self.assertRaises(ConnectionError),
        ):
            calculate(db, ids, {}, "fixture")
        partial = restore(db, ids)
        self.assertEqual(len(partial), 8)
        full = calculate(db, ids, partial, "fixture")
        self.assertEqual(digest(full), digest(calculate(Memory(), ids, {}, "fixture")))
        self.assertEqual(digest(restore(db, ids)), digest(full))
        db.items[next(iter(db.items))] = b"{}"
        with self.assertRaises(KeyError):
            restore(db, ids)

    def test_export(self):
        data = {"edition": "x", "version": 1, "timings": [1], "links": [2]}
        for d in [
            {},
            data | {"version": 2},
            data | {"edition": "y"},
            data | {"links": [4]},
            data | {"reviewKey": "x"},
        ]:
            with self.assertRaises(ValueError):
                package(d, "x", 1, {digest(data)})
        with self.assertRaises(ValueError):
            package(data, "x", 1, set())

    def test_selection(self):
        self.assertIsNone(next_trial("T", [False, False]))
        self.assertIsNone(select([]))
        a = {"score": 0.4, "coverage": 0.8, "cu": 1, "critical": False}
        self.assertTrue(improve(a, a | {"cu": 0.8}))

    def test_pdf(self):
        results = examples()
        seal = digest(results)
        s = {
            "run": "run-1234567890abcdef",
            "seal": seal,
            "adapters": {k: "ADAPTER_PASS" for k in results},
            "started": utc(),
            "finished": utc(),
            "commit": "a" * 40,
        }
        files = artifacts(s, {"adapter_checks": technical(results, seal)})
        csvrows = list(
            csv.DictReader(io.StringIO(files["01", "deneyler.csv"].decode()))
        )
        self.assertEqual(
            len(csvrows), len(json.loads(files["01", "ilerleme.json"])["adapters"])
        )
        text = subprocess.check_output(
            ["pdftotext", "-", "-"], input=files["01", "SON_DURUM.pdf"]
        ).decode()
        self.assertEqual(text.count("\f"), 2)
        self.assertIn("ÖLÇÜLMEDİ", text)
        for row in csvrows:
            self.assertIn(row["experiment"], text)

    def test_external(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.zip"
            with ZipFile(path, "w") as z:
                z.writestr(
                    "02_SES_ESLESTIRME/manifests/audio.jsonl",
                    encoded_inline({"audio_id": "demo", "download_authorized": False}),
                )
            self.assertEqual(scan(path, "audio"), {"WAIT_RIGHTS_EXTERNAL": 1})


def encoded_inline(obj):
    return json.dumps(obj)


class OtherChecks(unittest.TestCase):
    def test_models_closed(self):
        from suite_audio import ctc_words, transcript
        from suite_text import model_encoder

        with self.assertRaises(ValueError):
            transcript(None, None, "en", catalog()["A03"], {})
        with self.assertRaises(ValueError):
            ctc_words(None, None, "ru", [], {})
        with self.assertRaises(ValueError):
            model_encoder(None, {}, [])([], catalog()["T07"])

    def test_access_restriction(self):
        from datetime import date

        from preflight import SCOPES, eligibility, enrich

        row = {
            "book_id": "test",
            "publication": "p",
            "section": "s",
            "basis": "doc",
            "authorized": True,
            "cloud_authorized": True,
            "expires": "2099-01-01",
            "permissions": dict.fromkeys(SCOPES, True),
        }
        result = enrich(
            row,
            {
                "test": {"edition_id": "v1", "language": "tr"},
                "*": {"cloudTransferAllowed": False},
            },
        )
        self.assertEqual(eligibility(result, "text", date.today()), "LOCAL_ONLY")
        self.assertNotIn("cloudTransferAllowed", row)

    def test_playback_scenarios(self):
        p = Playback()
        for speed in (0.75, 1, 1.25, 1.5, 1.75, 2):
            for t in [2100, 120, 530, 119]:
                ticket = p.change()
                ms = round((t / speed) * speed)
                current = active([{"start_ms": 120, "end_ms": 530}], ms)
                self.assertEqual(bool(current), t == 120)
                p.update(ticket, ["آ"] if current else [])
                p.change(True)
                self.assertNotEqual(p.update(ticket, ["late"]), ["late"])

    def test_chunked(self):
        from suite_store import LIMIT, Store

        class Temp:
            def write(self, area, name, body):
                self.parts.append(body)

        db = Temp()
        db.parts = []
        raw = b"x" * (LIMIT + 1)
        packet = Store.chunks(db, "03", "test", raw)
        self.assertEqual(len(packet["hashes"]), 2)
        self.assertEqual(b"".join(db.parts), raw)
