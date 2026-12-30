"""Single-writer synthetic queue. Nothing here can allocate a Colab runtime."""

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baslat import check, encoded, require, seed
from otonom import DAG, lock, put, sha, version, work
from private_store import Store

STATUS = "01_Durum"
CP = "03_Kontrol_Noktalari"
CONTROL = "control.json"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def policy():
    return dict(
        schema=1,
        campaign="fixture-" + version()[:20],
        revision=version(),
        inputs={k: sha(v) for k, v in seed().items()},
        accelerators=[],
        cu=0,
        seconds=0,
        thresholds=json.loads(seed()["plan.json"])["metrics"],
        release=False,
        mode="synthetic_only",
    )


def control(store, cmd):
    data, _ = store.read(STATUS, CONTROL)
    cfg = policy()
    if data is None:
        require(cmd == "tick", "not initialized")
        state = dict(**cfg, start=int(time.time()), pause=False, stop=False)
        state["end"] = state["start"] + 86400
        store.save(STATUS, CONTROL, encoded(state))
    else:
        state = json.loads(data)
        require(
            set(state) == set(cfg) | {"start", "end", "pause", "stop"}
            and encoded({k: state[k] for k in cfg}) == encoded(cfg),
            "policy mismatch",
        )
        require(
            type(state["start"]) is int
            and state["end"] == state["start"] + 86400
            and type(state["pause"]) is type(state["stop"]) is bool,
            "control",
        )
    prefix = "action-" + cfg["campaign"] + "-"
    total = store.series(STATUS, prefix)
    prior = sha(encoded(state))
    for i in range(1, total + 1):
        raw, _ = store.read(STATUS, f"{prefix}{i:03}.json")
        event = json.loads(raw)
        require(
            set(event) == {"previous", "action"}
            and event["previous"] == prior
            and event["action"] in ("pause", "resume", "stop")
            and not state["stop"],
            "control chain",
        )
        state.update(pause=event["action"] == "pause", stop=event["action"] == "stop")
        prior = sha(raw)
    if cmd in ("pause", "resume", "stop"):
        require(not state["stop"] or cmd == "stop", "stopped")
        if (state["pause"], state["stop"]) != (cmd == "pause", cmd == "stop"):
            store.save(
                STATUS,
                f"{prefix}{total + 1:03}.json",
                encoded(dict(previous=prior, action=cmd)),
            )
            state.update(pause=cmd == "pause", stop=cmd == "stop")
    return state


def checkpoint(store, base, cmd, steps):
    rev = version()
    prefix = "fixture-" + rev[:20]
    folder = base / prefix
    folder.mkdir()
    latest = None
    last = 0
    # Append-only generations capture RUNNING and DONE including verified output bytes.
    count = store.series(CP, prefix + "-")
    require(count <= 30, "journal full")
    for i in range(1, count + 1):
        raw, _ = store.read(CP, f"{prefix}-{i:03}.json")
        require(raw is not None, "missing checkpoint")
        frame = json.loads(raw)
        state = frame["state"]
        require(
            frame["previous"] == latest
            and state["revision"] == rev
            and set(state["jobs"]) == set(DAG),
            "chain",
        )
        done = sum(t["status"] == "DONE" for t in state["jobs"].values())
        require(
            state["done"] == done
            and (state["status"] == "FIXTURE_COMPLETE") == (done == len(DAG))
            and state["synthetic_only"] is True,
            "progress",
        )
        for k in DAG:
            item = state["jobs"][k]
            if item["status"] == "DONE":
                b = encoded(frame["outputs"][k])
                require(sha(b) == item["sha256"], "digest")
                put(folder / (k + ".json"), b)
        put(folder / "state.json", encoded(state))
        latest = sha(raw)
        last = i

    progress, _ = store.read(STATUS, "ilerleme.json")
    if progress is not None:
        require(json.loads(progress)["checkpoint"] == latest, "missing generation")
    prior = last
    if last and (state["status"] == "FIXTURE_COMPLETE" or cmd != "tick"):
        return state, last, 0, latest
    require(cmd == "tick", "no checkpoint")
    prior_jobs = encoded(state["jobs"]) if last else None

    def persist(path, s):
        nonlocal last, latest, prior_jobs
        if encoded(s["jobs"]) == prior_jobs:
            return
        outputs = {
            k: json.loads((path / (k + ".json")).read_bytes())
            for k in DAG
            if s["jobs"][k]["status"] == "DONE"
        }
        raw = encoded(dict(previous=latest, state=s, outputs=outputs, cu=0))
        store.save(CP, f"{prefix}-{last + 1:03}.json", raw)
        prior_jobs = encoded(s["jobs"])
        last += 1
        latest = sha(raw)

    state = work(base, steps=steps, checkpoint=persist)
    return state, last, last - prior, latest


def run(store, cmd, steps):
    start = time.monotonic()
    cfg = control(store, cmd)
    if cmd in ("pause", "resume", "stop") or (
        cmd == "tick"
        and (
            cfg["pause"] or cfg["stop"] or not cfg["start"] <= time.time() < cfg["end"]
        )
    ):
        return {
            "status": "STOPPED"
            if cfg["stop"]
            else "PAUSED"
            if cfg["pause"] or time.time() >= cfg["end"]
            else "PENDING"
        }
    with tempfile.TemporaryDirectory() as tmp:
        s, n, added, digest = checkpoint(store, Path(tmp), cmd, steps)
    summary = dict(
        status=s["status"],
        done=s["done"],
        generation=n,
        new_frames=added,
        attempts={k: v["attempts"] for k, v in s["jobs"].items()},
        digest=digest,
        checked=utc(),
    )
    if cmd in ("tick", "report") and s["status"] == "FIXTURE_COMPLETE":
        from summary_files import publish

        publish(store, cfg, s, digest, time.monotonic() - start)
        summary["report"] = "VERIFIED"
    summary["paused"] = cfg["pause"]
    summary["stopped"] = cfg["stop"]
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd",
        choices=[
            "tick",
            "plan",
            "status",
            "resume",
            "pause",
            "stop",
            "report",
            "self-test",
        ],
    )
    p.add_argument("--steps", type=int, choices=range(1, 5), default=4)
    p.add_argument("--drive", action="store_true")
    a = p.parse_args()
    if a.cmd == "self-test":
        return check(True)["status"]
    if a.cmd == "plan" or not a.drive:
        return policy()
    with lock(Path(tempfile.gettempdir()) / ("sync-init-" + str(os.getuid()))):
        return run(Store(), a.cmd, a.steps)


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except Exception as exc:
        import traceback

        print(
            "WAIT_REVIEW",
            type(exc).__name__,
            [
                (Path(x.filename).name, x.lineno)
                for x in traceback.extract_tb(exc.__traceback__)[-3:]
            ],
        )
        sys.exit(2)
