"""Time-bounded T4 execution of versioned independent examples."""

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import requests

from baslat import HERE, encoded, require
from research_input import TEXT, speech
from research_ledger import acquire, balance, current, pack, recover
from suite_catalog import CTC, catalog, closed, digest, gate

sys.path.insert(0, str(HERE.parent))
from pilot.auth import colab
from pilot.jupyter import Jupyter
from pilot.mcp import MCP
from pilot.runtime import Runtime


def read_retry(fn, *args, **kwargs):
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def directive(commit):
    # Caller supplies an externally approved budget. A Drive document cannot enable allocation.
    return dict(
        closed(),
        mode="research",
        allowed_input_ids=[digest(TEXT)],
        allowed_operations=["inference", "alignment", "cloud"],
        accelerators=["T4"],
        approved_code_revision=commit,
        cu_limit_total=float(os.environ["RS_CU"]),
        runtime_seconds_total=int(os.environ["RS_SECONDS"]),
        expires_at_utc=os.environ["RS_EXPIRY"],
    )


def request():
    specs = catalog()
    models = {
        k: specs[k] for k in ("T03", "A01", "T01", "A03", "T05", "T07", "A04", "A05")
    }
    models.update({"C" + lang: {"model": model} for lang, model in CTC.items()})
    return {"text": TEXT, "models": models}


def upload(j, name, b):
    j.req(
        "/api/contents/content/" + name,
        "PUT",
        timeout=25,
        json={
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(b).decode(),
        },
    )


def check_job(c, commit, prior, seconds, inputs=None):
    require(
        gate(
            c,
            trusted=True,
            revision=commit,
            inputs=[digest(TEXT)] if inputs is None else inputs,
            operations=["inference", "alignment", "cloud"],
            hardware="T4",
            exclusive=True,
            spent=prior,
            seconds=seconds,
        )
        == "READY",
        "policy",
    )
    require(
        0 < c["cu_limit_total"] <= 100 and 0 < c["runtime_seconds_total"] <= 144000,
        "limits",
    )


def run(store, commit):
    c = directive(commit)
    generation, prior, elapsed, _history = balance(store)
    check_job(c, commit, prior, elapsed)
    require(
        os.getenv("RS_EXECUTE") == commit
        and generation == int(os.environ["RS_GENERATION"]),
        "untrusted run",
    )
    jobs, attempts = recover(store)
    data = request()
    for k, spec in list(data["models"].items()):
        old = jobs.get(k, {})
        if (
            old.get("status") == "DONE"
            or attempts.get(k, 0) >= 3
            or old.get("reason") == "license"
        ):
            del data["models"][k]
        elif old.get("revision"):
            spec["revision"] = old["revision"]
    if not data["models"]:
        return "NO_PENDING_MODELS"
    if jobs.get("A03", {}).get("tracks"):
        data["previous"] = jobs["A03"]["tracks"]
    return _execute(store, commit, c, generation, prior, elapsed, data, speech(), None)


def run_passages(store, commit, blob, approval, selection, grant):
    """Grant must come from a separately authenticated user instruction, never the archive."""
    from campaign import check_control
    from research_input import read_passages
    from research_report import passage_report
    from research_results import evaluate_passages, passage_plan
    from research_sources import budget_matches

    require(
        hashlib.sha256(approval).hexdigest() == os.environ["RS_SHA"], "approval digest"
    )
    doc = json.loads(approval)
    data = read_passages(blob, doc, selection)
    req, jobs = passage_plan(data, commit)
    control = directive(commit)
    require(
        budget_matches(doc, control) and doc.get("budget_approved") is True, "budget"
    )
    require(
        doc.get("start_requested") is True
        and doc.get("release") is False
        and doc.get("training") is False
        and {"text_alignment", "private_metrics"} <= set(doc["allowed_operations"]),
        "scope",
    )
    require(
        doc.get("stop_on_first_limit") is True
        and all(
            doc.get(k) is False
            for k in ("renew_automatically", "reset_on_resume", "allow_paid_topup")
        ),
        "limits",
    )
    ids = sorted(side["identity"] for side in data["sides"].values())
    require(
        grant
        and grant.get("allowed_input_ids") == ids
        and grant.get("approved_code_revision") == commit
        and grant.get("cloudTransferAllowed") is True
        and grant.get("personalLocalUseOnly") is False
        and grant.get("pilot_cloud_allowed") is True
        and grant.get("scope") == "private_T01_T08",
        "WAIT_RIGHTS",
    )
    require(
        os.getenv("RS_GRANT_SHA") == digest(grant)
        and os.getenv("RS_EXECUTE") == commit,
        "untrusted",
    )
    require(
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip()
        == commit
        and not subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE),
        "revision",
    )
    flags = check_control(store, "status")
    require(not flags["stop"] and not flags["pause"], "stopped")
    generation, prior, elapsed, _ = balance(store)
    require(
        generation == grant["generation"] and type(grant["generation"]) is int,
        "one use",
    )
    control["allowed_input_ids"] = ids
    check_job(control, commit, prior, elapsed, ids)
    outputs = {}
    key = _execute(store, commit, control, generation, prior, elapsed, req, {}, outputs)
    rows = evaluate_passages(data, commit, outputs)
    closed_run = json.loads(store.read("03", key + "-closed.json"))
    return passage_report(store, key, data, rows, jobs, closed_run)


def _execute(store, commit, c, generation, prior, elapsed, data, pcm, outputs):
    passage = outputs is not None
    rt = Runtime(colab())
    require(not rt.listing(), "active runtime")
    before, rate = read_retry(rt.usage)
    require(rate == 0 and before > 0, "account usage")
    available = min(before, c["cu_limit_total"] - prior)
    expires = datetime.fromisoformat(c["expires_at_utc"]).timestamp()
    cutoff = int(
        min(
            expires - time.time(),
            c["runtime_seconds_total"] - elapsed,
            (available - 0.25) * 3600 / 5,
            1865,
        )
        - 65
    )
    require(cutoff >= 90, "headroom")

    data["hashes"] = {k: hashlib.sha256(v).hexdigest() for k, v in pcm.items()}
    kernel = (HERE / "research_kernel.py").read_bytes()
    compile(kernel, "research_kernel.py", "exec")
    store.write(
        "01",
        ("passage-policy-" + str(generation) + "-" if passage else "research-policy-")
        + commit[:12]
        + ".json",
        encoded(
            {
                "control": c,
                "source": "explicit_user_instruction",
                "scope": "passage" if passage else "independent",
                "input_hashes": {
                    k: hashlib.sha256(v).hexdigest() for k, v in pcm.items()
                },
                "kernel": hashlib.sha256(kernel).hexdigest(),
            }
        ),
    )
    marker, key = acquire(store, commit, c, generation)
    prefix = "passage-" + key if passage else key
    start = time.monotonic()
    rate = 0
    charged = 0
    recent = 0
    previous = None
    try:
        cutoff = min(cutoff, int(expires - time.time() - 65))
        require(cutoff > 0, "expired")
        with rt.t4(rid=marker["runtime"], timeout=cutoff) as (name, info):

            def monitor():
                nonlocal rate, charged
                b, r = read_retry(rt.usage)
                rate = max(r, rate)
                charged = max(charged, before - b)
                duration = time.monotonic() - start
                require(
                    time.time() + 65 < expires
                    and max(charged, rate * duration / 3600) + max(rate, 5) * 65 / 3600
                    < available
                    and r <= 5,
                    "stop",
                )

            monitor()
            print("T4 allocation confirmed", key, rate)
            j = Jupyter(info)
            upload(j, "research_kernel.py", kernel)
            upload(j, "request.json", json.dumps(data, ensure_ascii=False).encode())
            for lang, b in pcm.items():
                flac = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "s16le",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-i",
                        "pipe:0",
                        "-f",
                        "flac",
                        "pipe:1",
                    ],
                    input=b,
                    capture_output=True,
                    check=True,
                ).stdout
                for idx in range(0, len(flac), 49152):
                    upload(j, f"{lang}.{idx:06d}.part", flac[idx : idx + 49152])
                monitor()
            client = MCP(rt.h)
            with client.session(name) as sess:
                ack = client.execute(
                    sess,
                    """import subprocess,sys,os,shutil
assert shutil.disk_usage('/content').free>16*2**30
with open('/content/private.log','wb') as log:
 p=subprocess.Popen([sys.executable,'/content/research_kernel.py'],cwd='/content',stdout=log,stderr=log)
print('STARTED')""",
                )
                require(ack.strip() == "STARTED", "launch")
                last_check = 0
                seq = 0
                while True:
                    time.sleep(5)
                    if time.monotonic() - last_check > 15:
                        monitor()
                        last_check = time.monotonic()
                    res = read_retry(
                        j.req, "/api/contents/content?content=1", timeout=20
                    ).json()
                    if not any(x["name"] == "progress.json" for x in res["content"]):
                        require(time.monotonic() - start < 110, "startup")
                        continue
                    payload = read_retry(
                        j.req, "/files/content/progress.json", timeout=45
                    ).content
                    result = json.loads(payload)
                    if passage:
                        import io

                        import numpy as np

                        for model, record in result["jobs"].items():
                            if record["status"] != "DONE":
                                continue
                            spec = data["models"][model]
                            ident = spec["vector_id"]
                            require(
                                record["vector_id"] == ident
                                and record["revision"] == spec["revision"]
                                and record["device"].startswith("cuda"),
                                "binding",
                            )
                            if ident not in outputs:
                                raw = read_retry(
                                    j.req,
                                    "/files/content/" + ident + ".npy",
                                    timeout=45,
                                ).content
                                require(
                                    hashlib.sha256(raw).hexdigest() == record["sha256"],
                                    "vector integrity",
                                )
                                outputs[ident] = np.load(
                                    io.BytesIO(raw), allow_pickle=False
                                )
                                store.chunks("03", "vectors-" + ident, raw)
                    fingerprint = digest(
                        [result.get("active"), list(result["jobs"]), result["complete"]]
                    )
                    if previous != fingerprint or time.monotonic() - recent > 210:
                        seq += 1
                        packet = {
                            "captured": current(),
                            "elapsed": time.monotonic() - start,
                            "rate": rate,
                            "observed": charged,
                            "data": result,
                        }
                        store.write("03", f"{prefix}-part-{seq:04}.json", pack(packet))
                        recent = time.monotonic()
                        previous = fingerprint
                        print(
                            "progress",
                            result.get("gpu"),
                            result.get("active"),
                            [
                                (
                                    k,
                                    x["status"],
                                    x.get("stage"),
                                    x.get("error"),
                                    x.get("http"),
                                    x.get("line"),
                                    x.get("reason"),
                                )
                                for k, x in result["jobs"].items()
                            ],
                            result.get("fatal"),
                        )
                    if result["complete"]:
                        break
                store.write("03", prefix + "-result.json", pack(result))
            require(
                not client.call("list_sessions", parent=name).get("sessions"),
                "MCP sessions",
            )
    finally:
        duration = time.monotonic() - start
        if "runtimes/" + marker["runtime"] not in read_retry(rt.listing) and hasattr(
            rt, "elapsed"
        ):
            after = read_retry(rt.cu)
            delta = before - after
            final = {
                "owner": marker["owner"],
                "seconds": duration,
                "charge": max(charged, delta, max(rate, 1.32) * duration / 3600),
                "observed_delta": delta,
                "peak_rate": rate,
                "confirmed": True,
                "closed": current(),
                "remaining": rt.remaining,
            }
            store.write("03", key + "-closed.json", encoded(final))
            print("verified closure", duration, delta, rate, rt.remaining)
    return key
