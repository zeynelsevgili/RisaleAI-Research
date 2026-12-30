import json
import uuid
from pathlib import Path

import requests

from .auth import drive

ROOT = "https://www.googleapis.com/"


def save(data, name=None):
    h = drive()
    config = Path(__file__).resolve().parents[1] / ".pilot-folder"
    if config.exists():
        folder = config.read_text().strip()
    else:
        r = requests.get(
            ROOT + "drive/v3/files",
            params={
                "q": "name='RisaleAI_Codex_Pilot' and trashed=false and mimeType='application/vnd.google-apps.folder'",
                "fields": "nextPageToken,files(id)",
            },
            headers=h,
            timeout=10,
            allow_redirects=False,
        )
        r.raise_for_status()
        listing = r.json()
        if listing.get("nextPageToken") or len(listing["files"]) != 1:
            raise ValueError("ambiguous folder")
        folder = listing["files"][0]["id"]

    def get(fid, **params):
        r = requests.get(
            ROOT + "drive/v3/files/" + fid,
            params=params,
            headers=h,
            timeout=15,
            allow_redirects=False,
        )
        r.raise_for_status()
        return r

    f = get(folder, fields="shared,trashed,mimeType").json()
    if (
        f.get("shared") is not False
        or f.get("trashed")
        or f["mimeType"] != "application/vnd.google-apps.folder"
    ):
        raise ValueError("folder")
    name = name or "pilot03-" + uuid.uuid4().hex + ".json"
    mime = {"json": "application/json", "csv": "text/csv", "md": "text/markdown"}[
        name.rsplit(".", 1)[1]
    ]
    meta = json.dumps({"name": name, "parents": [folder]}).encode()
    b = uuid.uuid4().hex
    delim = b"--" + b.encode()
    body = (
        b"".join(
            delim
            + f"\r\nContent-Type: {kind}; charset=UTF-8\r\n\r\n".encode()
            + part
            + b"\r\n"
            for kind, part in (("application/json", meta), (mime, data))
        )
        + delim
        + b"--\r\n"
    )
    r = requests.post(
        ROOT + "upload/drive/v3/files",
        params={"uploadType": "multipart", "fields": "id,shared,parents"},
        headers=h | {"Content-Type": "multipart/related; boundary=" + b},
        data=body,
        timeout=20,
        allow_redirects=False,
    )
    r.raise_for_status()
    obj = r.json()
    if (
        obj.get("shared") is not False
        or obj["parents"] != [folder]
        or get(obj["id"], alt="media").content != data
    ):
        raise ValueError("Drive verification")
    print("Drive verified", name)
    return name
