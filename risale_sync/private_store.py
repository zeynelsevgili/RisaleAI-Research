"""Only the verified synthetic subtree. No OAuth state on disk."""

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import requests

from baslat import require
from drive_hazirla import BASE, FIELDS, FOLDER, TAG, Client, safe, verified

TYPES = {"json": "application/json", "pdf": "application/pdf", "csv": "text/csv"}
LABEL = "sync-fixture-v1"


class Store:
    def __init__(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pilot.auth import drive

        self.api = Client(drive())
        self.dirs = verified(
            self.api, os.environ["RISALE_SYNC_FOLDER"], os.environ["RISALE_SYNC_EMAIL"]
        )
        self.upload = 0.0
        self.ids = {}

    def lookup(self, area, name, mime):
        parent = self.dirs[area]
        obj = self.api.find(parent, name)
        if obj is None:
            return None
        require(obj["appProperties"].get("manager") == LABEL, "foreign")
        fid = safe(obj, name, mime, parent)
        self.ids[name] = fid
        return fid

    def create(self, area, name, mime, data=None):
        meta = json.dumps(
            dict(
                parents=[self.dirs[area]],
                name=name,
                mimeType=mime,
                appProperties={**TAG, "manager": LABEL},
            )
        ).encode()
        if data is None:
            obj = self.api.call(
                "POST", "drive/v3/files", {"fields": FIELDS}, meta, "application/json"
            )
        else:
            b = uuid.uuid4().hex
            payload = (
                b"".join(
                    f"--{b}\r\nContent-Type: {kind}\r\n\r\n".encode() + part + b"\r\n"
                    for kind, part in [("application/json", meta), (mime, data)]
                )
                + f"--{b}--\r\n".encode()
            )
            obj = self.api.call(
                "POST",
                "upload/drive/v3/files",
                {"uploadType": "multipart", "fields": FIELDS},
                payload,
                "multipart/related; boundary=" + b,
            )
        fid = safe(obj, name, mime, self.dirs[area])
        require(self.lookup(area, name, mime) == fid, "ambiguous creation")
        return fid

    def experiment(self, name):
        require(re.fullmatch("fixture-[a-f0-9]{20}", name), "experiment")
        area = "02_Deneyler"
        self.dirs["run"] = self.lookup(area, name, FOLDER) or self.create(
            area, name, FOLDER
        )

    def fetch(self, fid):
        r = requests.get(
            BASE + "drive/v3/files/" + fid,
            params={"alt": "media"},
            headers=self.api.headers,
            allow_redirects=False,
            timeout=20,
        )
        require(r.status_code == 200 and len(r.content) < 2000000, "read")
        return r.content, r.headers.get("ETag")

    def read(self, area, name):
        fid = self.lookup(area, name, TYPES[name.split(".")[-1]])
        return self.fetch(fid) if fid else (None, None)

    def series(self, area, prefix):
        require(re.fullmatch("[a-z0-9-]+", prefix), "prefix")
        query = (
            "'"
            + self.dirs[area]
            + "' in parents and trashed=false and name contains '"
            + prefix
            + "'"
        )
        listing = self.api.call(
            "GET",
            "drive/v3/files",
            {
                "q": query,
                "fields": "nextPageToken,incompleteSearch,files(name)",
                "pageSize": 1000,
            },
        )
        require(
            not listing.get("nextPageToken") and not listing.get("incompleteSearch"),
            "incomplete",
        )
        names = sorted(x["name"] for x in listing["files"])
        require(
            names == [f"{prefix}{i:03}.json" for i in range(1, len(names) + 1)],
            "series gap",
        )
        return len(names)

    def save(self, area, name, data):
        start = time.monotonic()
        mime = TYPES[name.split(".")[-1]]
        fid = self.lookup(area, name, mime)
        if fid:
            old, _ = self.fetch(fid)
            require(old == data, "immutable version conflict")
            return
        fid = self.create(area, name, mime, data)
        require(self.api.read(fid) == data, "readback")
        self.upload += time.monotonic() - start
