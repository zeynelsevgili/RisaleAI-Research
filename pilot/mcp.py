import json
import uuid
from contextlib import contextmanager

import requests

BASE = "https://colaboratory.googleapis.com/"


def events(lines):
    data = []
    for line in lines:
        if line == "":
            if data:
                body = "\n".join(data).strip()
                data = []
                if body and body not in ("ping", "keepalive", "[DONE]"):
                    yield json.loads(body)
        elif line == "data" or line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise ValueError("incomplete SSE")


def parse(response, request_id, allow_ack=False):
    response.raise_for_status()
    kind = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if kind == "application/json":
        messages = [response.json()]
    elif kind == "text/event-stream":
        response.encoding = "utf-8"
        messages = events(response.iter_lines(chunk_size=1, decode_unicode=True))
    else:
        raise ValueError("media type")
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.get("jsonrpc") != "2.0"
            or msg.get("id") != request_id
            or "method" in msg
        ):
            continue
        result = msg.get("result")
        if "error" in msg or not isinstance(result, dict) or result.get("isError"):
            raise RuntimeError("RPC")
        obj = result.get("structuredContent")
        if allow_ack and obj == {}:
            return {}
        if not obj:
            text = "".join(
                item["text"]
                for item in result.get("content", [])
                if item.get("type") == "text"
            ).strip()
            if not text:
                raise ValueError("empty content")
            obj = json.loads(text)
        if allow_ack and obj == {}:
            return {}
        if not isinstance(obj, dict) or not obj:
            raise ValueError("invalid result")
        if obj.get("executionError") is not None or obj.get("outputTruncated"):
            raise RuntimeError("execution")
        return obj
    raise ValueError("missing response")


class MCP:
    def __init__(self, h):
        self.headers = h | {"Accept": "application/json, text/event-stream"}

    def call(self, tool, **args):
        rid = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
        with requests.post(
            BASE + "mcp",
            headers=self.headers,
            json=payload,
            timeout=65 if tool == "execute_code" else 8,
            stream=True,
            allow_redirects=False,
        ) as r:
            print(tool, r.status_code, r.headers.get("Content-Type", "").split(";")[0])
            return parse(r, rid, tool in ("delete_session", "list_sessions"))

    @contextmanager
    def session(self, parent):
        obj = self.call("create_session", parent=parent)
        name = obj.get("name") or obj.get("session", {}).get("name")
        if not name or not name.startswith(parent + "/sessions/"):
            raise ValueError("session")
        try:
            yield name
        finally:
            self.call("delete_session", name=name)

    def execute(self, session, code):
        eid = str(uuid.uuid4())
        obj = self.call("execute_code", session=session, code=code, executionId=eid)
        if obj.get("executionId", eid) != eid or not obj.get("stdout"):
            raise ValueError("missing stdout")
        return obj["stdout"]
