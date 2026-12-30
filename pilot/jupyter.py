import base64
import datetime
import json
import os
import subprocess
import time
import uuid
from urllib.parse import urlencode, urlsplit

import requests
import websocket


class Jupyter:
    def __init__(self, info):
        p = urlsplit(info["url"])
        print("host", p.hostname, p.port or 443)
        if (
            p.scheme != "https"
            or not p.hostname.endswith(".prod.r.colab.dev")
            or p.username
            or p.query
            or p.port not in (None, 443)
        ):
            raise ValueError("unexpected destination")
        self.root = info["url"].rstrip("/")
        self.token = info["token"]
        r = subprocess.run(
            [
                "curl",
                "-s",
                "--max-time",
                "7",
                "-o",
                "/dev/null",
                "-w",
                "%{http_connect} %{time_appconnect} %{http_code}",
                "https://" + p.hostname + "/",
            ],
            capture_output=True,
            check=False,
        )
        print("CONNECT TLS HTTP exit", r.stdout.decode(), r.returncode)
        r.check_returncode()

    def req(self, path, method="GET", **kw):
        r = requests.request(
            method,
            self.root + path,
            headers={"X-Colab-Runtime-Proxy-Token": self.token},
            timeout=kw.pop("timeout", 9),
            allow_redirects=False,
            **kw,
        )
        print("Jupyter", method, r.status_code)
        if not 200 <= r.status_code < 300:
            raise ValueError("Jupyter")
        return r

    def upload(self, data):
        self.req(
            "/api/contents/content/input.json",
            "PUT",
            json={
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode(),
            },
        )

    def download(self, name):
        return self.req("/files/content/" + name + ".json").content

    def execute(self, code):
        kid = self.req("/api/kernels", "POST", json={"name": "python3"}).json()["id"]
        sid = str(uuid.uuid4())
        mid = str(uuid.uuid4())
        query = urlencode({"session_id": sid, "colab-runtime-proxy-token": self.token})
        url = "wss" + self.root[5:] + "/api/kernels/" + kid + "/channels?" + query
        opts = {}
        if os.getenv("REQUESTS_CA_BUNDLE"):
            opts["ca_certs"] = os.environ["REQUESTS_CA_BUNDLE"]
        sock = websocket.create_connection(
            url,
            timeout=10,
            sslopt=opts,
            redirect_limit=0,
            header={"X-Colab-Runtime-Proxy-Token": self.token},
        )
        try:
            print("WS", sock.status)
            if sock.status != 101:
                raise ValueError("upgrade")
            head = {
                "msg_id": mid,
                "msg_type": "execute_request",
                "username": "pilot",
                "session": sid,
                "date": datetime.datetime.now(datetime.UTC).isoformat(),
                "version": "5.3",
            }
            body = {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            }
            sock.send(
                json.dumps(
                    {
                        "header": head,
                        "parent_header": {},
                        "metadata": {},
                        "channel": "shell",
                        "content": body,
                        "buffers": [],
                    }
                )
            )
            output = ""
            end = time.monotonic() + 22
            while time.monotonic() < end:
                msg = json.loads(sock.recv())
                if msg.get("parent_header", {}).get("msg_id") != mid:
                    continue
                typ = msg["header"]["msg_type"]
                c = msg["content"]
                if typ == "stream" and c["name"] == "stdout":
                    output += c["text"]
                if typ == "error":
                    raise RuntimeError("kernel")
                if typ == "status" and c["execution_state"] == "idle" and output:
                    return output
            raise TimeoutError()
        finally:
            sock.close()
