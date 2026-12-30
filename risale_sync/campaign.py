"""Single, closed research campaign. No runtime allocation or real input upload."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from baslat import HERE, T, encoded, require
from otonom import lock
from suite_catalog import (
    CTC,
    DIRECTIONS,
    ID,
    SPLIT,
    TARGETS,
    catalog,
    closed,
    digest,
    validate,
)
from suite_examples import examples
from suite_metrics import technical
from suite_report import artifacts
from suite_store import Store


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def keys():
    shared = ["suite_examples.py", "suite_catalog.py"]
    modules = {
        "T": [HERE / "suite_text.py", T / "src/flow.py"],
        "A": [HERE / "suite_audio.py", *HERE.glob("Risale*/02*/src/words.py")],
        "M": [HERE / "suite_panels.py", HERE / "suite_text.py"],
    }
    out = {}
    for k, spec in catalog().items():
        files = modules[k[0]] + [HERE / f for f in shared]
        out[k] = digest(
            [
                spec,
                [sha(f.read_bytes()) for f in files],
                SPLIT["id"],
                42,
                "synthetic-only-v1",
                DIRECTIONS,
                [out["A03"], out["T02"]] if k.startswith("M") else [],
            ]
        )
    return out


def check_control(store, cmd):
    data = store.read("01", "control.json")
    if data is None:
        require(cmd == "tick", "not initialized")
        data = encoded(closed())
        store.write("01", "control.json", data)
    c = json.loads(data)
    validate(c)
    require(c["mode"] == "synthetic_only", "external authority required")
    previous = sha(data)
    actions = sorted(
        x["name"]
        for x in store.listing(store.dirs["01"])
        if x["name"].startswith("action-")
    )
    for i, name in enumerate(actions, 1):
        require(name == f"action-{i:04}.json" and not c["stop"], "transition")
        raw = store.read("01", name)
        action = json.loads(raw)
        require(
            set(action) == {"previous", "mode"}
            and action["previous"] == previous
            and action["mode"] in ("pause", "resume", "stop"),
            "action",
        )
        previous = sha(raw)
        c.update(pause=action["mode"] == "pause", stop=action["mode"] == "stop")
    if cmd in ("pause", "resume", "stop"):
        require(not c["stop"] or cmd == "stop", "terminal")
        if (c["pause"], c["stop"]) != (cmd == "pause", cmd == "stop"):
            store.write(
                "01",
                f"action-{len(actions) + 1:04}.json",
                encoded({"previous": previous, "mode": cmd}),
            )
            c.update(pause=cmd == "pause", stop=cmd == "stop")
    return c


def restore(store, jobkeys):
    outputs = {}
    names = {x["name"] for x in store.listing(store.dirs["03"])}
    for family in "TAM":
        subset = {k: v for k, v in jobkeys.items() if k.startswith(family)}
        name = family + "-" + digest(subset) + ".json"
        if name not in names:
            for old in names:
                if not old.startswith(family + "-") or not old.endswith(".json"):
                    continue
                packet = json.loads(store.read("03", old))
                require(digest(packet["outputs"]) == packet["seal"], "old checkpoint")
                for key, expected in subset.items():
                    if packet["keys"].get(key) == expected:
                        outputs[key] = packet["outputs"][key]
            continue
        packet = json.loads(store.read("03", name))
        require(
            packet["keys"] == subset
            and set(packet["outputs"]) == set(subset)
            and digest(packet["outputs"]) == packet["seal"],
            "checkpoint",
        )
        outputs.update(packet["outputs"])
    return outputs


def calculate(store, jobkeys, prior, run, mode="synthetic_only"):
    if mode == "research":
        from research_runner import run as infer

        return infer(store, run)
    require(mode == "synthetic_only", "mode")
    batch = dict(prior)

    def save(key, result):
        result["run_id"] = run
        batch[key] = result
        subset = {k: v for k, v in jobkeys.items() if k[0] == key[0]}
        if set(subset) <= set(batch):
            packet = {k: batch[k] for k in subset}
            store.write(
                "03",
                key[0] + "-" + digest(subset) + ".json",
                encoded(
                    {
                        "keys": subset,
                        "outputs": packet,
                        "seal": digest(packet),
                        "attempts": 1,
                    }
                ),
            )

    return examples(prior, save)


def view(state):
    return {
        "run": state["run"],
        "status": state.get("status")
        or ("WAIT_INPUT" if not state["authorized"] else "PENDING"),
        "checkpoint": state["seal"],
        "verified": len(state["adapters"]),
        "real_done": state["real_done"],
        "attempts": state["attempts"],
        "cu": state["cu"],
        "opened": state["runtimes_opened"],
        "next_trigger": state["next_trigger"],
        "checked": utc(),
    }


def verify(store, index, repair=None):
    for path, checksum in index.items():
        area, name = path.split("/")
        data = store.read(area, name)
        if data is None and repair and (area, name) in repair:
            data = repair[area, name]
            require(sha(data) == checksum, "version mismatch")
            store.write(area, name, data)
        require(data is not None and sha(data) == checksum, "report integrity")


def execute(store, cmd, commit):
    if len(store.dirs) < 5:
        return {"status": "WAIT_INPUT", "initialized": False}
    c = check_control(store, cmd)
    if cmd in ("stop", "resume", "pause") or (
        cmd == "tick" and (c["pause"] or c["stop"])
    ):
        return {
            "status": "STOPPED" if c["stop"] else "PAUSED" if c["pause"] else "PENDING"
        }
    jobkeys = keys()
    run = (
        "run-"
        + digest(
            [
                jobkeys,
                sha((HERE / "suite_metrics.py").read_bytes()),
                sha((HERE / "suite_report.py").read_bytes()),
            ]
        )[:16]
    )
    # Keep the first status set at the campaign root. Subsequent versions are immutable siblings.
    status_names = [x["name"] for x in store.listing(store.dirs["01"])]
    first = store.read("01", "primary.json")
    if first is None and cmd == "tick":
        first = encoded({"run": run})
        store.write("01", "primary.json", first)
    if first and json.loads(first)["run"] != run:
        if run not in status_names and cmd == "status":
            return {"status": "PENDING"}
        if run in status_names or cmd == "tick":
            store.subdir("01", "version", run)
            store.dirs["01"] = store.dirs["version"]
        else:
            raise ValueError("no report")
    index = store.read("01", "index-" + run + ".json")
    if index:
        obj = json.loads(index)
        folder = store.api.find(store.dirs["02"], run)
        from drive_hazirla import FOLDER

        store.dirs["run"] = store.safe(folder, store.dirs["02"], run, FOLDER)
        snapshot = store.read("03", run + ".json")
        require(sha(snapshot) == obj["files"]["03/" + run + ".json"], "snapshot")
        snap = json.loads(snapshot)
        verify(
            store,
            obj["files"],
            artifacts(snap["state"], snap["metrics"]) if cmd == "report" else None,
        )
        state = json.loads(store.read("01", "ilerleme.json"))
        require(digest(restore(store, jobkeys)) == state["seal"], "resume")
        return dict(
            view(state),
            reprocessed=0,
            paused=c["pause"],
            stopped=c["stop"],
            inventory=store.inventory,
        )
    if cmd == "status":
        return {
            "status": "PENDING",
            "restored": len(restore(store, jobkeys)),
            "cu": 0,
            "paused": c["pause"],
            "next_trigger": None,
        }
    prior = restore(store, jobkeys)
    require(cmd == "tick" or len(prior) == 22, "report needs results")
    store.subdir("02", "run", run)
    config = store.read("run", "config.json")
    if config is None:
        config = encoded(
            {
                "id": ID,
                "run": run,
                "split": SPLIT,
                "thresholds": TARGETS,
                "catalog": catalog(),
                "ctc_candidates": CTC,
                "keys": jobkeys,
                "started": utc(),
                "commit": commit,
            }
        )
        store.write("run", "config.json", config)
    conf = json.loads(config)
    require(conf["keys"] == jobkeys and conf["id"] == ID, "config")
    store.write(
        "00",
        "selection-" + run + ".json",
        encoded({"selected": [], "directions": DIRECTIONS, "split": SPLIT}),
    )
    start = time.monotonic()
    outputs = calculate(store, jobkeys, prior, run) if len(prior) < 22 else prior
    seal = digest(outputs)
    checks = technical(outputs, seal)
    snapshot = store.read("03", run + ".json")
    if snapshot is None:
        state = {
            "campaign": ID,
            "run": run,
            "started": conf["started"],
            "finished": utc(),
            "commit": conf["commit"],
            "seal": seal,
            "adapters": {k: v["status"] for k, v in outputs.items()},
            "attempts": {k: 1 for k in outputs},
            "authorized": 0,
            "real_done": 0,
            "real_blocked": 22,
            "real_failed": 0,
            "cu": 0,
            "remaining_cu": 0,
            "runtimes_opened": 0,
            "next_trigger": None,
            "device": "WAIT_DEVICE",
            "cloud_trigger": "WAIT_CAPABILITY",
            "inventory": store.inventory,
        }
        metrics = {
            "adapter_checks": checks,
            "real_quality": None,
            "real_comparison": None,
            "eta": None,
            "real_audio_seconds": None,
            "cu_per_hour": None,
            "cu_per_1000": None,
            "download": None,
            "hardware": "local-simulation",
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "vram": None,
            "through_checkpoint_seconds": time.monotonic() - start,
            "upload_seconds": store.upload,
            "network_body_bytes": store.api.transferred,
            "model_load": None,
            "real_time_factor": None,
        }
        snapshot = encoded({"state": state, "metrics": metrics})
        store.write("03", run + ".json", snapshot)
    snap = json.loads(snapshot)
    state = snap["state"]
    require(state["seal"] == seal, "snapshot")
    files = artifacts(state, snap["metrics"])
    hashes = {"run/config.json": sha(config), "03/" + run + ".json": sha(snapshot)}
    for (area, name), body in files.items():
        store.write(area, name, body)
        hashes[area + "/" + name] = sha(body)
    store.write("run", "hashes.json", encoded(hashes))
    hashes["run/hashes.json"] = sha(encoded(hashes))
    store.write("01", "index-" + run + ".json", encoded({"files": hashes}))
    return dict(view(state), reprocessed=22 - len(prior))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "cmd",
        choices=[
            "self-test",
            "plan",
            "tick",
            "report",
            "status",
            "pause",
            "resume",
            "stop",
        ],
    )
    p.add_argument("--drive", action="store_true")
    p.add_argument(
        "--mode", choices=["synthetic_only", "research"], default="synthetic_only"
    )
    a = p.parse_args()
    if a.cmd == "plan":
        return catalog()
    if a.cmd == "self-test":
        result = examples()
        require(len(technical(result, digest(result))) == 22, "suite")
        return {"adapter_tests": len(result), "models_loaded": 0}
    require(a.drive, "explicit Drive required")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()

    require(
        git("branch", "--show-current") == "sync/01-otonom"
        and not git("status", "--porcelain", "--", ".", "../pilot"),
        "branch",
    )
    with lock(Path(tempfile.gettempdir()) / ("sync-init-" + str(os.getuid()))):
        if a.mode == "research":
            store = Store()
            if a.cmd in ("pause", "resume", "stop"):
                return {"status": check_control(store, a.cmd)["stop"]}
            cfg = check_control(store, "status")
            from research_report import publish

            commit = git("rev-parse", "HEAD")
            if a.cmd == "tick":
                require(not cfg["stop"] and not cfg["pause"], "stopped")
                calculate(store, None, None, commit, a.mode)
            return publish(store, commit, a.cmd in ("tick", "report"))
        return execute(Store(a.cmd == "tick"), a.cmd, git("rev-parse", "HEAD"))


if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001 - only return redacted errors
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
