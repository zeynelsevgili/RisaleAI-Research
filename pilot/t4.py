"""Explicit T4 opt-in. No automatic retries or hardware substitution."""

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

from .auth import colab
from .mcp import MCP
from .runtime import Runtime, stop


def over_limit(delta, rate, elapsed):
    # Account readings can lag. Reserve time to tear down both resources.
    return delta >= 0.75 or max(delta, rate * elapsed / 3600) + rate * 25 / 3600 >= 0.95


@contextmanager
def watch(rt, samples):
    done = threading.Event()

    def sample():
        balance, rate = rt.usage()
        elapsed = time.monotonic() - rt.start
        delta = rt.before - balance
        samples.append({"seconds": elapsed, "rate": rate, "delta": delta})
        print("usage", round(elapsed, 2), rate, delta)
        if over_limit(delta, rate, elapsed):
            raise RuntimeError("budget")

    def poll():
        while not done.wait(4):
            try:
                sample()
            except Exception:  # noqa: BLE001 - abort if accounting fails
                if not done.is_set():
                    os.kill(os.getpid(), signal.SIGUSR1)
                return

    sample()
    previous = signal.signal(signal.SIGUSR1, stop)
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(7)
        signal.signal(signal.SIGUSR1, previous)


def validate(d):
    hw = d["hardware"]
    if (
        not hw["cuda_available"]
        or hw["gpu"].split()[-1] != "T4"
        or hw["gpu_sum_squares"] != 338350
    ):
        raise ValueError("GPU proof")
    if len(set(d["truth"])) != 100 or len(d["rows"]) != 8:
        raise ValueError("shape")
    for row in d["rows"]:
        if row["method"].startswith("GPU") and row["gpu_peak_mib"] <= 0:
            raise ValueError("memory")
        if len(row["samples_ms"]) != 20 or min(row["samples_ms"]) <= 0:
            raise ValueError("samples")
        ids = row["ordered_ids"]
        if len(ids) != row["batch"] or any(len(set(a)) != 10 for a in ids):
            raise ValueError("top10")
        if [a[0] for a in ids] != d["truth"][: len(ids)]:
            raise ValueError("top1")


def run():
    h = colab()
    rt = Runtime(h)
    client = MCP(h)
    job = (
        Path(__file__).with_name("vector_job.py").read_text()
        + "\nimport json\nprint(json.dumps(benchmark(),allow_nan=False))"
    )
    compile(job, "vector_job", "exec")
    folder = Path("results") / ("pilot04-" + uuid.uuid4().hex)
    folder.mkdir(parents=True)
    print(folder)
    samples = []
    result = {}
    try:
        with rt.t4() as (name, _), watch(rt, samples):
            try:
                with client.session(name) as sess:
                    result = json.loads(client.execute(sess, job))
                    validate(result)
                    print("GPU verified")
            finally:
                listing = client.call("list_sessions", parent=name)
                result["sessions_left"] = len(listing.get("sessions", []))
                print("sessions left", result["sessions_left"])
    finally:
        if "rows" in result:
            result.update(
                run=folder.name,
                usage=samples,
                elapsed=getattr(rt, "elapsed", None),
                remaining=getattr(rt, "remaining", None),
            )
            file = folder / (folder.name + ".json")
            file.write_text(json.dumps(result, indent=2))
            result["cu_delta"] = rt.before - rt.cu()
            file.write_text(json.dumps(result, indent=2))
            print("delta", result["cu_delta"])
    if result["sessions_left"]:
        raise RuntimeError("sessions remain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accelerator", choices=["T4"], required=True)
    parser.parse_args()
    sys.excepthook = lambda t, v, b: print(
        "error",
        t.__name__,
        [(Path(x.filename).name, x.lineno) for x in traceback.extract_tb(b)[-4:]],
        getattr(getattr(v, "response", None), "status_code", None),
    )
    run()
