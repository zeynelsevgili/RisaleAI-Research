"""Drive generated IDs are single-use. Never replace an uncertain claim."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import requests

from baslat import encoded, require
from suite_catalog import ID, digest, validate
from suite_store import BASE, FIELDS, LABEL, valid_id


def current():
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_json(store, name):
    b = store.read("03", name)
    return json.loads(b) if b else None


def claim(store, fid, name, payload):
    mime = "application/json"
    meta = {
        "id": valid_id(fid),
        "name": name,
        "appProperties": LABEL,
        "parents": [store.dirs["03"]],
        "mimeType": mime,
    }
    boundary = uuid.uuid4().hex
    body = (
        b"".join(
            f"--{boundary}\r\nContent-Type: application/json\r\n\r\n".encode()
            + encoded(v)
            + b"\r\n"
            for v in [meta, payload]
        )
        + f"--{boundary}--\r\n".encode()
    )
    r = requests.post(
        BASE + "upload/drive/v3/files",
        params={"uploadType": "multipart", "fields": FIELDS},
        data=body,
        headers={
            **store.api.headers,
            "Content-Type": "multipart/related; boundary=" + boundary,
        },
        timeout=20,
        allow_redirects=False,
    )
    if r.status_code == 409:
        return False
    require(
        r.status_code == 200
        and store.safe(r.json(), store.dirs["03"], name, mime) == fid,
        "claim",
    )
    require(store.api.read(fid) == encoded(payload), "claim readback")
    return True


def bootstrap(store):
    name = "research-slots-v1.json"
    obj = read_json(store, name)
    if obj is None:
        ids = store.api.call(
            "GET", "drive/v3/files/generateIds", {"count": 101, "space": "drive"}
        )["ids"]
        obj = {"campaign": ID, "ids": ids}
        store.write("03", name, encoded(obj))
    require(obj["campaign"] == ID and len(set(obj["ids"])) == 101, "slots")
    return obj


def race(store):
    ids = bootstrap(store)["ids"]
    if read_json(store, "research-lock-test.json"):
        return

    def run(i):
        return claim(store, ids[0], "research-lock-test.json", {"test": i})

    with ThreadPoolExecutor(2) as pool:
        wins = list(pool.map(run, [1, 2]))
    require(sum(wins) == 1, "lock failed")
    store.write(
        "03",
        "research-lock-proof.json",
        encoded({"winners": sum(wins), "contenders": 2}),
    )


def balance(store):
    files = {o["name"] for o in store.listing(store.dirs["03"])}
    cost = seconds = 0.0
    history = []
    for generation in range(1, 101):
        key = f"research-{generation:03}"
        if key + ".json" not in files:
            require(
                not any(
                    f"research-{g:03}.json" in files for g in range(generation + 1, 101)
                ),
                "missing claim",
            )
            return generation, cost, seconds, history
        start = read_json(store, key + ".json")
        final = read_json(store, key + "-closed.json")
        require(
            final
            and final["confirmed"]
            and final["owner"] == start["owner"]
            and final["seconds"] >= 0
            and final["charge"] >= 0,
            "unresolved session",
        )
        history.append(final)
        cost += final["charge"]
        seconds += final["seconds"]
    raise ValueError("slot limit")


def acquire(store, revision, config, expected):
    validate(config)
    generation, _cost, _seconds, _history = balance(store)
    require(generation == expected, "stale generation")
    require(store.read("03", "research-lock-proof.json"), "lock unverified")
    slots = read_json(store, "research-slots-v1.json")
    token = uuid.uuid4().hex
    key = f"research-{generation:03}"
    marker = {
        "owner": token,
        "revision": revision,
        "started": current(),
        "runtime": "pilot-" + token,
        "budget": digest(config),
        "generation": generation,
    }
    require(claim(store, slots["ids"][generation], key + ".json", marker), "busy")
    return marker, key


def pack(data):
    import base64
    import zlib

    return encoded(
        {
            "zlib": base64.b64encode(
                zlib.compress(
                    json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                )
            ).decode()
        }
    )


def recover(store, audit=None):
    import base64
    import re
    import zlib

    latest = {}
    for item in store.listing(store.dirs["03"]):
        name = item["name"]
        if re.fullmatch(r"research-\d{3}-(?:part-\d{4}|result)\.json", name):
            key = name[:12]
            latest[key] = max(latest.get(key, ""), name)
    jobs = {}
    attempts = {}
    for name in sorted(latest.values()):
        raw = read_json(store, name)
        if "zlib" in raw:
            raw = json.loads(zlib.decompress(base64.b64decode(raw["zlib"])))
        data = raw.get("data", raw)
        if audit is not None:
            audit.append(
                {
                    "generation": int(name[9:12]),
                    "complete": data.get("complete"),
                    "gpu": data.get("gpu"),
                    "cuda": data.get("cuda"),
                    "torch": data.get("torch"),
                    "failures": [
                        {"id": k, **v}
                        for k, v in data["jobs"].items()
                        if v["status"] != "DONE"
                    ],
                }
            )
        for key, value in data["jobs"].items():
            attempts[key] = attempts.get(key, 0) + 1
            if jobs.get(key, {}).get("status") != "DONE":
                jobs[key] = value
    return jobs, attempts
