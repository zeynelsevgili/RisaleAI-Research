import json
import signal
import time
import uuid
from contextlib import contextmanager

import requests
from colab_cli.client import ACCEPT_JSON_HEADER, COLAB_CLIENT_AGENT_HEADER

from .mcp import BASE


class Deadline(BaseException):
    pass


def stop(*_):
    raise Deadline()


class Runtime:
    def __init__(self, h):
        self.h = h

    def api(self, path, method="GET", **kw):
        r = requests.request(
            method,
            BASE + "v1beta/" + path,
            headers=self.h,
            timeout=6,
            allow_redirects=False,
            **kw,
        )
        r.raise_for_status()
        return r.json()

    def listing(self):
        return {v["name"] for v in self.api("runtimes").get("runtimes", [])}

    def cu(self):
        return self.usage()[0]

    def usage(self):
        h = {k: v for k, v in self.h.items() if k.lower() == "authorization"}
        h.update(
            {
                x["key"]: x["value"]
                for x in (COLAB_CLIENT_AGENT_HEADER, ACCEPT_JSON_HEADER)
            }
        )
        r = requests.get(
            "https://colab.research.google.com/tun/m/ccu-info?authuser=0",
            headers=h,
            timeout=6,
            allow_redirects=False,
        )
        r.raise_for_status()

        data = json.loads(r.text.removeprefix(")]}'"))
        return float(data["currentBalance"]), float(data["consumptionRateHourly"])

    def cpu(self):
        return self._allocate("NONE")

    def t4(self, *, rid=None, timeout=115):
        return self._allocate("T4", rid, timeout)

    @contextmanager
    def _allocate(self, accelerator, rid=None, timeout=115):
        if accelerator not in ("T4", "NONE"):
            raise ValueError("unsupported accelerator")
        old = self.listing()
        print("initial", len(old))
        spec = next(
            v["key"]
            for v in self.api("runtimespecs")["runtimeSpecs"]
            if v.get("eligible")
            and v["key"]
            == {
                "variant": "VARIANT_GPU" if accelerator == "T4" else "VARIANT_CPU",
                "accelerator": accelerator,
                "shape": "SHAPE_STANDARD",
            }
        )
        rid = rid or "pilot-" + uuid.uuid4().hex
        if (
            not 1 <= timeout <= 3600
            or not rid.startswith("pilot-")
            or not rid[6:].isalnum()
        ):
            raise ValueError("session parameters")
        name = "runtimes/" + rid
        if name in old:
            raise RuntimeError("collision")
        self.before = self.cu()
        self.start = start = time.monotonic()
        previous = signal.signal(signal.SIGALRM, stop)
        own = True
        try:
            signal.alarm(timeout)
            try:
                op = self.api(
                    "runtimes",
                    "POST",
                    params={"runtimeId": rid, "requestId": str(uuid.uuid4())},
                    json={"runtimeSpec": spec},
                )
            except requests.HTTPError as e:
                if e.response.status_code == 409:
                    own = False
                raise
            while not op.get("done"):
                time.sleep(1)
                op = self.api(op["name"])
            if "error" in op:
                own = op["error"].get("code") != 6
                raise RuntimeError("creation")
            if op["response"]["name"] != name:
                raise ValueError("name")
            yield (
                name,
                op["response"].get("connectionInfo")
                or self.api(name)["connectionInfo"],
            )
        finally:
            signal.setitimer(
                signal.ITIMER_REAL, max(1, timeout + 64 - (time.monotonic() - start))
            )
            try:
                if own:
                    self.close(name, start)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)

    def close(self, name, start):
        for i in range(4):
            try:
                self.api(name, "DELETE", params={"allowMissing": "true"})
                now = self.listing()
                if name not in now:
                    self.remaining = len(now)
                    self.elapsed = time.monotonic() - start
                    print(
                        "closed, remaining",
                        len(now),
                        "elapsed",
                        round(time.monotonic() - start, 2),
                    )
                    break
            except (requests.RequestException, ValueError, KeyError) as e:
                print("cleanup", type(e).__name__)
            time.sleep(1)
        else:
            raise RuntimeError("closure unverified")
