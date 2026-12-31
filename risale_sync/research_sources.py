"""Bounded private archive inventory. Archive scripts and flags are evidence, never commands."""

import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import requests

from baslat import require
from drive_hazirla import BASE, valid_id
from preflight import scan
from suite_catalog import ID

OPERATIONS = ("personal", "download", "cloud", "timecodes", "publication")
STATES = {"VERIFIED_ALLOWED", "PERSONAL_USE", "LOCAL_ONLY", "UNKNOWN", "RESTRICTED"}


def rights(source, decision, today):
    out = dict.fromkeys(OPERATIONS, "UNKNOWN")
    if not decision:
        return out
    require(
        decision["schema"] == 1
        and decision["source"] == source
        and decision["basis"]
        and decision["version"],
        "evidence",
    )
    if date.fromisoformat(decision["expires"]) < today:
        return out
    for op, state in decision["operations"].items():
        require(op in OPERATIONS and state in STATES, "scope")
        out[op] = state
    return out


def eligible(decisions, operations):
    return all(
        decisions.get(op) == "VERIFIED_ALLOWED"
        or (op == "personal" and decisions.get(op) in ("PERSONAL_USE", "LOCAL_ONLY"))
        for op in operations
    )


def approved_hashes(doc, filename):
    if isinstance(doc, dict):
        for k, v in doc.items():
            if k == filename:
                if isinstance(v, str):
                    yield v.lower()
                elif isinstance(v, dict):
                    yield str(v.get("sha256", "")).lower()
            if v == filename and isinstance(doc.get("sha256"), str):
                yield doc["sha256"].lower()
            yield from approved_hashes(v, filename)
    elif isinstance(doc, list):
        for v in doc:
            yield from approved_hashes(v, filename)


def budget_matches(doc, control):
    # A match is informational. Only the external directive can grant a budget.
    import math
    from datetime import UTC, datetime

    if not isinstance(doc, dict):
        return False
    body = doc.get("budget", doc)
    if not isinstance(body, dict):
        return False

    def consistent(keys, expected):
        vals = [o[k] for o in (body, doc) for k in keys if k in o]
        return bool(vals) and all(type(v) is not bool and v == expected for v in vals)

    if (
        not consistent(("campaign_id", "campaignId"), ID)
        or not consistent(("accelerators",), ["T4"])
        or control.get("accelerators") != ["T4"]
    ):
        return False
    for k, alias, limit in (
        ("cu_limit_total", "cuLimitTotal", 100),
        ("runtime_seconds_total", "runtimeSecondsTotal", 144000),
    ):
        n = control.get(k)
        if (
            type(n) not in (float, int)
            or not 0 < n <= limit
            or not math.isfinite(n)
            or not consistent((k, alias), n)
        ):
            return False
    exp = control.get("expires_at_utc")
    try:
        if (
            not isinstance(exp, str)
            or not exp.endswith("Z")
            or datetime.fromisoformat(exp) <= datetime.now(UTC)
        ):
            return False
    except ValueError:
        return False
    keys = (
        "max_concurrent_gpu",
        "maxConcurrentGpu",
        "max_concurrent_runtimes",
        "maxConcurrentRuntimes",
    )
    return (
        consistent(("expires_at_utc", "expiresAtUtc"), exp)
        and consistent(keys, 1)
        and all(type(o[k]) is int for o in (body, doc) for k in keys if k in o)
        and doc.get("budget_approved", True) is True
    )


def inspect(store, overlay=None, control=None):
    names = {
        "COMMON": "RisaleAI_Colab_Ortak_Veriler.zip",
        "TEXT": "RisaleAI_Colab_Metin.zip",
        "AUDIO": "RisaleAI_Colab_Ses.zip",
    }
    records = {}
    meta = {}
    for key in ("STATE", "AUTH_DIR", "APPROVAL", "INPUT", *names):
        fid = valid_id(os.environ["RS_" + key])
        r = requests.get(
            BASE + "drive/v3/files/" + fid,
            headers=store.api.headers,
            params={
                "fields": "name,parents,size,sha256Checksum,trashed,shared,ownedByMe"
            },
            timeout=15,
            allow_redirects=False,
        )
        records[key] = {"http": r.status_code}
        if not r.ok:
            continue
        obj = r.json()
        expected = names.get(
            key, {"APPROVAL": "approval.json", "INPUT": "00_Girdi"}.get(key, ID)
        )
        parent = "INPUT" if key in names else "AUTH_DIR" if key == "APPROVAL" else None
        if (
            obj.get("ownedByMe") is not True
            or obj.get("shared") is not False
            or obj.get("trashed") is not False
            or obj["name"] != expected
            or (parent and obj["parents"] != [os.environ["RS_" + parent]])
        ):
            records[key]["status"] = "OWNERSHIP_OR_PATH"
            continue
        if key == "STATE" and fid != store.dirs["01"]:
            raise ValueError("state")
        meta[key] = obj
    if "APPROVAL" not in meta or "AUTH_DIR" not in meta:
        return records
    require(int(meta["APPROVAL"]["size"]) <= 2**20, "size")
    data = store.api.read(os.environ["RS_APPROVAL"])
    require(hashlib.sha256(data).hexdigest() == os.environ["RS_SHA"], "approval digest")
    doc = json.loads(data.decode("utf-8-sig"))
    records["APPROVAL"]["hash_verified"] = True
    if control:
        records["APPROVAL"]["budget_matches"] = budget_matches(doc, control)

    for key, filename in names.items():
        if key not in meta or "INPUT" not in meta:
            continue
        expected = meta[key].get("sha256Checksum")
        if expected not in set(approved_hashes(doc, filename)):
            records[key]["status"] = "MISSING_APPROVED_DIGEST"
            continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "source.zip"
                h = hashlib.sha256()
                with (
                    requests.get(
                        BASE + "drive/v3/files/" + os.environ["RS_" + key],
                        headers=store.api.headers,
                        params={"alt": "media"},
                        stream=True,
                        timeout=60,
                        allow_redirects=False,
                    ) as r,
                    path.open("xb") as f,
                ):
                    require(r.status_code == 200, "read")
                    for b in r.iter_content(2**20):
                        h.update(b)
                        f.write(b)
                require(
                    h.hexdigest() == expected
                    and path.stat().st_size == int(meta[key]["size"]),
                    "archive",
                )
                records[key]["counts"] = scan(path, key.lower(), overlay or {})
                with ZipFile(path) as z:
                    records[key]["scripts"] = [
                        Path(n).name
                        for n in z.namelist()
                        if Path(n).name
                        in (
                            "extract_sources.py",
                            "corpus_research.py",
                            "validate_export.py",
                            "test_audio.py",
                        )
                    ]
        except (ValueError, OSError, requests.RequestException):
            records[key]["status"] = "WAIT_REVIEW"
    return records
