import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from baslat import encoded, write_seed
from preflight import SCOPES, gate, scan
from worker import CONTROL, CP, STATUS, checkpoint, control, policy


class Memory:
    def __init__(self):
        self.data = {}
        self.fail = False

    def series(self, area, prefix):
        return sum(a == area and n.startswith(prefix) for a, n in self.data)

    def read(self, area, name):
        return self.data.get((area, name)), None

    def save(self, area, name, data, previous=None):
        self.data[area, name] = data
        if self.fail and name.endswith("002.json"):
            raise ConnectionError()


class Recovery(unittest.TestCase):
    def setUp(self):
        self.api = Memory()

    def step(self, n=4):
        with tempfile.TemporaryDirectory() as d:
            return checkpoint(self.api, Path(d), "tick", n)

    def test_disconnected_after_save(self):
        self.api.fail = True
        with self.assertRaises(ConnectionError):
            self.step()
        self.api.fail = False
        s, n, added, digest = self.step()
        self.assertEqual((s["done"], n, added), (4, 8, 6))
        self.assertEqual(self.step()[2:], (0, digest))
        self.assertTrue(all(t["attempts"] == 1 for t in s["jobs"].values()))

    def test_lost_process(self):
        from otonom import work

        script = """import os,sys
from otonom import work
def crash(folder,state):
    if state['done']==1:os._exit(73)
work(sys.argv[1],checkpoint=crash)
"""
        with tempfile.TemporaryDirectory() as d:
            child = subprocess.run(
                [sys.executable, "-B", "-c", script, d],
                cwd=Path(__file__).parent,
                check=False,
            )
            self.assertEqual(child.returncode, 73)
            state = work(Path(d))
            self.assertEqual(state["done"], 4)
            self.assertTrue(all(t["attempts"] == 1 for t in state["jobs"].values()))

    def test_disk_full(self):
        self.step(1)
        with (
            patch("worker.put", side_effect=OSError(28, "full")),
            self.assertRaises(OSError),
        ):
            self.step()
        self.assertEqual(self.step()[0]["jobs"]["text"]["attempts"], 1)

    def test_tamper(self):
        self.step(1)
        key = CP, policy()["campaign"] + "-002.json"
        obj = json.loads(self.api.data[key])
        obj["outputs"]["text"] = {}
        self.api.data[key] = encoded(obj)
        with self.assertRaises(ValueError):
            self.step()

    def test_rights_cannot_expand(self):
        cfg = control(self.api, "tick")
        for key, v in [("cu", 1), ("url", "invalid"), ("accelerators", ["T4"])]:
            self.api.data[STATUS, CONTROL] = encoded({**cfg, key: v})
            with self.assertRaises(ValueError):
                control(self.api, "tick")

    def test_stop(self):
        control(self.api, "tick")
        self.assertTrue(control(self.api, "pause")["pause"])
        self.assertFalse(control(self.api, "resume")["pause"])
        control(self.api, "stop")
        with self.assertRaises(ValueError):
            control(self.api, "resume")

    def test_repo_protection(self):
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / ".git"
            marker.mkdir()
            (marker / "HEAD").touch()
            with self.assertRaises(ValueError):
                write_seed(Path(d) / "data")


class LocalZip(unittest.TestCase):
    def test_mixed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dummy.zip"
            content = b"abc"
            base = dict(
                sha256=hashlib.sha256(content).hexdigest(),
                bytes=3,
                publication="test",
                edition_id="ed",
                section="1",
                language="tr",
                basis="example",
                authorized=True,
                cloud_authorized=True,
                permissions=dict.fromkeys(SCOPES, True),
                expires="2099-01-01",
            )
            with ZipFile(path, "w") as z:
                rows = []
                for i, over in enumerate(
                    [
                        {},
                        dict(authorized=False),
                        dict(cloud_authorized=False),
                        dict(sha256="0" * 64),
                        dict(expires="2000-01-01"),
                    ]
                ):
                    name = f"{i}.txt"
                    z.writestr(name, content)
                    rows.append({**base, **over, "path": name})
                z.writestr("manifest.json", encoded({"files": rows}))
            before = path.read_bytes()
            self.assertEqual(
                scan(path, "text"),
                dict(
                    READY_FOR_REVIEW=1,
                    WAIT_RIGHTS_LOCAL=1,
                    LOCAL_ONLY=1,
                    BROKEN_DIGEST=1,
                    WAIT_RIGHTS_EXPIRED=1,
                ),
            )
            self.assertEqual(scan(path, "audio")["WAIT_RIGHTS_METADATA"], 4)
            self.assertEqual(before, path.read_bytes())

    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "unsafe.zip"
            with ZipFile(p, "w") as z:
                z.writestr("../file", "x")
            self.assertEqual(scan(p, "common"), {"BROKEN_ARCHIVE": 1})

    def test_gate(self):
        approval = dict(
            campaign="x",
            rights=True,
            accelerator_authorized=True,
            accelerator="T4",
            cu=0,
            seconds=1,
        )
        self.assertEqual(
            gate("x", approval, "READY_FOR_REVIEW", "T4", 1, 1), "WAIT_BUDGET"
        )
        self.assertEqual(
            gate("y", approval, "READY_FOR_REVIEW", "T4", 1, 1), "WAIT_RIGHTS"
        )
        self.assertEqual(
            gate("x", approval, "READY_FOR_REVIEW", "L4", 1, 1), "WAIT_REVIEW"
        )
