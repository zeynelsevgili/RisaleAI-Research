"""Local ZIP inspection. No extraction, credential access, or network requests."""

import argparse
import hashlib
import json
import re
import stat
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

SCOPES = ("local", "cloud", "download", "derivatives", "training", "redistribution")
KINDS = ("common", "text", "audio")
LIMIT = 16 * 1024 * 1024


def eligibility(row, kind, today, overlay=None):
    # External decisions are keyed by content digest, never read from the ZIP.
    if overlay is not None:
        from research_sources import eligible, rights

        source = row.get("sha256")
        decision = rights(source, overlay.get(source), today)
        required = ("personal", "cloud", "timecodes")
        if eligible(decision, required):
            return "READY"
        return next(
            (
                v
                for v in ("RESTRICTED", "LOCAL_ONLY", "UNKNOWN", "PERSONAL_USE")
                if any(decision[k] == v for k in required)
            ),
            "UNKNOWN",
        )
    if row.get("rights_origin") == "project_default":
        return "UNKNOWN"
    fields = ["publication", "edition_id", "section", "basis", "language"]
    if kind == "audio":
        fields += ["reader", "audio_source"]
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
        return "WAIT_RIGHTS_METADATA"
    if (
        row.get("personalLocalUseOnly") is True
        or row.get("cloudTransferAllowed") is False
    ):
        return (
            "LOCAL_ONLY"
            if row.get("authorized") is True
            and (row.get("permissions") or {}).get("local") is True
            else "WAIT_RIGHTS_LOCAL"
        )
    if kind == "audio" and row.get("download_authorized") is False:
        return "WAIT_RIGHTS_DOWNLOAD"
    flags = row.get("permissions")
    if not isinstance(flags, dict) or any(
        type(flags.get(k)) is not bool for k in SCOPES
    ):
        return "WAIT_RIGHTS_SCOPE"
    try:
        expiry = date.fromisoformat(row["expires"])
    except (KeyError, TypeError, ValueError):
        return "WAIT_RIGHTS_DATE"
    if expiry < today:
        return "WAIT_RIGHTS_EXPIRED"
    if row.get("authorized") is not True or not flags["local"]:
        return "WAIT_RIGHTS_LOCAL"
    if (
        not flags["cloud"]
        or row.get("cloud_authorized") is not True
        or not flags["derivatives"]
    ):
        return "LOCAL_ONLY"
    return "READY_FOR_REVIEW"


def valid_path(name):
    return (
        isinstance(name, str)
        and name
        and not name.startswith("/")
        and ":" not in name
        and "\\" not in name
        and ".." not in PurePosixPath(name).parts
    )


def inspect_row(z, prefix, row, kind, today, overlay=None):
    if not isinstance(row, dict) or not valid_path(row.get("path")):
        return "BROKEN_PATH"
    path = prefix + row["path"]
    if not path.lower().endswith(
        (".jsonl.gz", ".txt", ".jsonl", ".mp3", ".wav", ".m4a", ".flac")
    ):
        return "UNSUPPORTED_FORMAT"
    if path not in z.NameToInfo:
        return "BROKEN_MISSING"
    info = z.getinfo(path)
    if (
        type(row.get("bytes")) is not int
        or row["bytes"] != info.file_size
        or not 0 < info.file_size <= 2**30
    ):
        return "BROKEN_SIZE"
    if not isinstance(row.get("sha256"), str) or not re.fullmatch(
        "[0-9a-f]{64}", row["sha256"]
    ):
        return "BROKEN_DIGEST"
    with z.open(info) as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
            return "BROKEN_DIGEST"
    actual = (
        "audio" if path.lower().endswith((".mp3", ".wav", ".m4a", ".flac")) else kind
    )
    return eligibility(row, actual, today, overlay)


def access_metadata(z):
    access = {}
    for item in z.infolist():
        if not item.filename.endswith(("metadata/access.json", "metadata/books.json")):
            continue
        if item.file_size > LIMIT:
            raise ValueError("metadata")
        doc = json.loads(z.read(item))
        if not isinstance(doc, dict):
            raise TypeError("schema")
        for k in (
            "cloudTransferAllowed",
            "personalLocalUseOnly",
            "cloud_authorized",
            "download_authorized",
        ):
            if doc.get(k) is (k == "personalLocalUseOnly"):
                access.setdefault("*", {})[k] = doc[k]
        for category in ("books", "audio", "records"):
            group = doc.get(category, {})
            entries = (
                group.items()
                if isinstance(group, dict)
                else ((r.get("audio_id") or r.get("book_id"), r) for r in group)
            )
            for key, r in entries:
                if not key or not isinstance(r, dict):
                    raise ValueError("identity")
                previous = access.setdefault(str(key), {})
                for field, value in r.items():
                    field = {"editionId": "edition_id", "lang": "language"}.get(
                        field, field
                    )
                    if field in previous and previous[field] != value:
                        raise ValueError("conflict")
                    previous[field] = value
    return access


def enrich(row, metadata):
    if not isinstance(row, dict):
        return row
    keys = [row.get("book_id"), row.get("audio_id")]
    if (
        not any(keys)
        and isinstance(row.get("path"), str)
        and row["path"].startswith("corpus/")
    ):
        keys.append(PurePosixPath(row["path"]).name.removesuffix(".jsonl.gz"))
    merged = dict(row)
    for key in keys:
        if not key:
            continue
        for field, value in metadata.get(str(key), {}).items():
            if field in ("path", "bytes", "sha256", "url"):
                continue
            if field in merged and merged[field] != value:
                if field in ("edition_id", "language"):
                    return {}
                if field in (
                    "cloudTransferAllowed",
                    "authorized",
                    "cloud_authorized",
                    "download_authorized",
                ):
                    value = False
                elif field == "personalLocalUseOnly":
                    value = True
                elif field == "permissions":
                    value = {}
                else:
                    continue
            merged[field] = value
    return {**merged, **metadata.get("*", {})}


def scan(path, kind, overlay=None):
    counts = Counter()
    today = datetime.now(UTC).date()
    try:
        with ZipFile(path) as z:
            items = z.infolist()
            if (
                len(items) > 100000
                or sum(i.file_size for i in items) > 8 * 2**30
                or len(items) != len(z.NameToInfo)
                or any(
                    not valid_path(x.filename)
                    or x.flag_bits & 1
                    or x.file_size > max(1, x.compress_size) * 250
                    or stat.S_ISLNK(x.external_attr >> 16)
                    for x in items
                )
            ):
                return {"BROKEN_ARCHIVE": 1}
            if kind == "android":
                return {
                    "WAIT_REVIEW_CONTRACT": sum(
                        PurePosixPath(x.filename).name
                        in ("contract.json", "schema.json", "manifest.json")
                        for x in items
                    ),
                    "UNEXECUTED_VALIDATORS": sum(
                        x.filename.endswith(".py") for x in items
                    ),
                }
            metadata = access_metadata(z)
            candidates = [
                x
                for x in items
                if PurePosixPath(x.filename).name in ("manifest.json", "audio.jsonl")
                and not x.is_dir()
            ]
            if not candidates:
                return {"WAIT_REVIEW_NO_MANIFEST": 1}
            for m in candidates:
                if m.file_size > LIMIT:
                    counts["BROKEN_MANIFEST"] += 1
                    continue
                raw = z.read(m)
                prefix = m.filename.rpartition("/")[0]
                prefix = prefix + "/" if prefix else ""
                if m.filename.endswith(".jsonl"):
                    records = []
                    for line in raw.splitlines():
                        try:
                            records.append(json.loads(line))
                        except ValueError:
                            counts["BROKEN_RECORD"] += 1
                else:
                    records = json.loads(raw)["files"]
                if not isinstance(records, list) or not records:
                    counts["BROKEN_MANIFEST"] += 1
                    continue
                for original in records:
                    row = enrich(original, metadata)
                    if (
                        isinstance(row, dict)
                        and "path" not in row
                        and ("audio_id" in row or "url" in row)
                    ):
                        counts["WAIT_RIGHTS_EXTERNAL"] += 1
                        continue
                    try:
                        counts[inspect_row(z, prefix, row, kind, today, overlay)] += 1
                    except (BadZipFile, OSError, RuntimeError, ValueError):
                        counts["BROKEN_RECORD"] += 1
    except (
        BadZipFile,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        RecursionError,
        AttributeError,
    ):
        return {"BROKEN_ARCHIVE": 1}
    return dict(counts)


def gate(campaign, approval, record_status, accelerator, seconds, cu):
    """Classify only. Approval must come from a separate trusted local source."""
    if (
        record_status != "READY_FOR_REVIEW"
        or not campaign
        or approval.get("campaign") != campaign
        or approval.get("rights") is not True
    ):
        return "WAIT_RIGHTS"
    if (
        not accelerator
        or accelerator != approval.get("accelerator")
        or approval.get("accelerator_authorized") is not True
    ):
        return "WAIT_REVIEW"
    if (
        not all(
            type(n) in (int, float) and 0 < n < float("inf")
            for n in (seconds, cu, approval.get("seconds"), approval.get("cu"))
        )
        or seconds > approval["seconds"]
        or cu > approval["cu"]
    ):
        return "WAIT_BUDGET"
    return (
        "WAIT_REVIEW"
        if approval.get("exclusive_worker") is not True
        else "ELIGIBLE_FOR_REVIEW"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in KINDS:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--android", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            {
                k: scan(getattr(args, k), k)
                for k in KINDS + (("android",) if args.android else ())
            },
            indent=2,
        )
    )
