"""Campaign-only Drive access. Single writer, immutable artifacts and verified reads."""

import hashlib
import json
import os
import re
import sys
import time
import uuid
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from baslat import require, seed
from drive_hazirla import BASE, FIELDS, FOLDER, ROOT, Client, valid_id, verified
from suite_catalog import ID

LABEL = {"suite": ID, "schema": "1"}
MIMES = {
    "json": "application/json",
    "csv": "text/csv",
    "pdf": "application/pdf",
    "part": "application/octet-stream",
}
LIMIT = 1024 * 1024


def retry_delay(value, i):
    if not value:
        return 2**i
    try:
        return max(2**i, float(value))
    except ValueError:
        return max(2**i, parsedate_to_datetime(value).timestamp() - time.time())


class ClientV1(Client):
    transferred = 0

    def call(self, method, route, params, body=None, mime=None, raw=False):
        headers = dict(self.headers)
        if mime:
            headers["Content-Type"] = mime
        for i in range(3):
            try:
                r = requests.request(
                    method,
                    BASE + route,
                    params=params,
                    headers=headers,
                    data=body,
                    timeout=(6, 25),
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                if method != "GET" or i == 2:
                    raise
                time.sleep(2**i)
                continue
            self.transferred += len(r.content) + len(body or b"")
            if r.status_code == 200:
                return r.content if raw else r.json()
            if (
                method != "GET"
                or i == 2
                or r.status_code not in (429, 500, 502, 503, 504)
            ):
                raise RuntimeError("Drive")
            wait = retry_delay(r.headers.get("Retry-After"), i)
            if wait > 60:
                raise TimeoutError("defer")
            time.sleep(wait)
        raise TimeoutError()


def bind(api):
    email = api.account().strip().casefold()
    folder = os.getenv("RISALE_SYNC_FOLDER")
    if not folder:
        local = Path(__file__).resolve().parents[1] / ".pilot-folder"
        if local.exists():
            folder = local.read_text().strip()
        else:
            r = api.call(
                "GET",
                "drive/v3/files",
                {
                    "q": f"name='{ROOT}' and trashed=false and 'me' in owners and mimeType='{FOLDER}'",
                    "fields": "files(id),nextPageToken,incompleteSearch",
                },
            )
            require(
                len(r["files"]) == 1
                and not r.get("nextPageToken")
                and not r.get("incompleteSearch"),
                "ambiguous",
            )
            folder = r["files"][0]["id"]
    pin = hashlib.sha256((email + "\n" + valid_id(folder)).encode()).hexdigest()
    require(
        email == os.getenv("RISALE_SYNC_EMAIL", email).strip().casefold()
        and pin == os.environ.get("SUITE_PIN"),
        "wrong target",
    )
    return verified(api, folder, email)


class Store:
    def __init__(self, initialize=False):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pilot.auth import drive

        self.api = ClientV1(drive())
        self.dirs = {}
        self.upload = 0.0
        roots = bind(self.api)
        self.inventory = {}
        for area, parent in sorted(roots.items()):
            k = area[:2]
            if k == "05":
                continue
            if k == "00":
                existing = self.listing(parent)
                self.inventory["additional"] = len(
                    [o for o in existing if o["name"] not in seed() and o["name"] != ID]
                )
            if k in ("00", "01") and os.getenv("RS_STATE"):
                if k == "00":
                    require(parent == os.environ["RS_INPUT"], "input binding")
                obj = (
                    self.api.get(valid_id(os.environ["RS_STATE"]))
                    if k == "01"
                    else self.api.find(parent, ID)
                )
            else:
                obj = self.api.find(parent, ID)
            if obj:
                self.dirs[k] = self.safe(obj, parent, ID, FOLDER)
            elif initialize:
                self.dirs[k] = self.create(parent, ID, FOLDER, None)
        if "00" in self.dirs:
            self.inventory["campaign_inputs"] = len(
                [
                    o
                    for o in self.listing(self.dirs["00"])
                    if o.get("appProperties", {}).get("suite") != ID
                ]
            )

    def listing(self, parent):
        r = self.api.call(
            "GET",
            "drive/v3/files",
            {
                "q": f"'{valid_id(parent)}' in parents and trashed=false",
                "fields": f"files({FIELDS}),nextPageToken,incompleteSearch",
                "pageSize": 1000,
            },
        )
        require(
            not r.get("nextPageToken") and not r.get("incompleteSearch"), "inventory"
        )
        return r["files"]

    def safe(self, obj, parent, name, mime):
        require(
            obj["name"] == name
            and obj.get("parents") == [parent]
            and obj["mimeType"] == mime
            and obj.get("shared") is False
            and obj.get("ownedByMe") is True
            and obj.get("trashed") is False
            and obj.get("appProperties") == LABEL,
            "foreign",
        )
        return valid_id(obj["id"])

    def create(self, parent, name, mime, data):
        meta = json.dumps(
            {
                "name": name,
                "mimeType": mime,
                "parents": [parent],
                "appProperties": LABEL,
            }
        ).encode()
        if data is None:
            obj = self.api.call(
                "POST", "drive/v3/files", {"fields": FIELDS}, meta, "application/json"
            )
        else:
            boundary = uuid.uuid4().hex
            body = (
                b"".join(
                    f"--{boundary}\r\nContent-Type: {kind}\r\n\r\n".encode()
                    + part
                    + b"\r\n"
                    for kind, part in [("application/json", meta), (mime, data)]
                )
                + f"--{boundary}--\r\n".encode()
            )
            obj = self.api.call(
                "POST",
                "upload/drive/v3/files",
                {"fields": FIELDS, "uploadType": "multipart"},
                body,
                "multipart/related; boundary=" + boundary,
            )
        fid = self.safe(obj, parent, name, mime)
        require(
            self.safe(self.api.find(parent, name), parent, name, mime) == fid,
            "collision",
        )
        return fid

    def subdir(self, area, key, name):
        parent = self.dirs[area]
        obj = self.api.find(parent, name)
        self.dirs[key] = (
            self.safe(obj, parent, name, FOLDER)
            if obj
            else self.create(parent, name, FOLDER, None)
        )

    def read(self, area, name):
        parent = self.dirs[area]
        obj = self.api.find(parent, name)
        if not obj:
            return None
        fid = self.safe(obj, parent, name, MIMES[name.split(".")[-1]])
        require(int(obj["size"]) <= LIMIT, "oversize")
        data = self.api.read(fid)
        require(len(data) == int(obj["size"]), "short")
        return data

    def write(self, area, name, data):
        require(len(data) <= LIMIT, "chunk required")
        before = time.monotonic()
        old = self.read(area, name)
        if old is None:
            fid = self.create(self.dirs[area], name, MIMES[name.split(".")[-1]], data)
            require(self.api.read(fid) == data, "readback")
            self.upload += time.monotonic() - before
        else:
            require(old == data, "conflict")
            fid = self.api.find(self.dirs[area], name)["id"]
        return fid

    def chunks(self, area, key, data):
        require(re.fullmatch("[a-z0-9-]+", key), "key")
        hashes = []
        for i in range(0, len(data), LIMIT):
            part = data[i : i + LIMIT]
            token = hashlib.sha256(part).hexdigest()
            self.write(area, f"{key}-{i // LIMIT}-{token}.part", part)
            hashes.append(token)
        return {
            "hashes": hashes,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
