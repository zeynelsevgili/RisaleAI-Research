import json
import unittest

from requests import Response

from pilot.mcp import parse


class TestMCP(unittest.TestCase):
    def read(self, body, sse=False):
        r = Response()
        r.status_code = 200
        r._content = body.encode()
        r._content_consumed = True
        r.headers["Content-Type"] = (
            "text/event-stream" if sse else "application/json"
        ) + "; charset=utf-8"
        return parse(r, "x")

    def rpc(self, obj):
        return json.dumps({"jsonrpc": "2.0", "id": "x", "result": obj})

    def test_json(self):
        self.assertEqual(
            self.read(
                self.rpc({"content": [{"type": "text", "text": '{"stdout":"ok"}'}]})
            ),
            {"stdout": "ok"},
        )

    def test_stream(self):
        body = self.rpc({"structuredContent": {"stdout": "ok"}}).replace(
            ",", ",\ndata: ", 1
        )
        s = (
            ': ping\n\ndata: keepalive\n\ndata: {"jsonrpc":"2.0","method":"progress"}\n\ndata: {"jsonrpc":"2.0","id":"y","result":{}}\n\nevent: message\ndata: '
            + body
            + "\n\n"
        )
        self.assertEqual(self.read(s, True)["stdout"], "ok")

    def test_errors(self):
        for bad in (
            "",
            "bad",
            "{}",
            self.rpc({}),
            self.rpc({"isError": True}),
            *[
                self.rpc({"structuredContent": v})
                for v in ({"executionError": {}}, {"outputTruncated": True})
            ],
        ):
            with self.assertRaises((ValueError, RuntimeError)):
                self.read(bad)
        with self.assertRaises(ValueError):
            self.read(": ping\n\n", True)

    def test_session_cleanup_on_failure(self):
        from unittest.mock import patch

        from pilot.mcp import MCP

        calls = []

        def post(url, **kw):
            payload = kw["json"]
            args = payload["params"]
            calls.append(args)
            obj = {"name": "runtimes/test/sessions/s"} if len(calls) == 1 else {}
            r = Response()
            r.status_code = 200
            r.headers["Content-Type"] = "application/json"
            r._content_consumed = True
            r._content = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"structuredContent": obj},
                }
            ).encode()
            return r

        with (
            patch("pilot.mcp.requests.post", side_effect=post),
            self.assertRaises(ArithmeticError),
            MCP({}).session("runtimes/test"),
        ):
            raise ArithmeticError()
        self.assertEqual(
            calls[1],
            {
                "name": "delete_session",
                "arguments": {"name": "runtimes/test/sessions/s"},
            },
        )

    def test_execution_once(self):
        from unittest.mock import patch

        from pilot.mcp import MCP

        client = MCP({})
        with patch.object(client, "call", side_effect=TimeoutError()) as call:
            with self.assertRaises(TimeoutError):
                client.execute("s", "print(1)")
            call.assert_called_once()
            self.assertTrue(call.call_args.kwargs["executionId"])

    def test_cpu_cleanup(self):
        from unittest.mock import Mock

        from pilot.runtime import Runtime

        rt = Runtime({})
        rt.cu = Mock(return_value=1)
        rt.listing = Mock(return_value={"runtimes/old"})
        deleted = []

        def api(path, method="GET", **kw):
            if path == "runtimespecs":
                return {
                    "runtimeSpecs": [
                        {
                            "eligible": True,
                            "key": {
                                "variant": "VARIANT_CPU",
                                "accelerator": "NONE",
                                "shape": "SHAPE_STANDARD",
                            },
                        }
                    ]
                }
            if method == "POST":
                return {
                    "done": True,
                    "response": {
                        "name": "runtimes/" + kw["params"]["runtimeId"],
                        "connectionInfo": {"test": True},
                    },
                }
            if method == "DELETE":
                deleted.append(path)

        rt.api = api
        with self.assertRaises(ArithmeticError), rt.cpu() as (name, _):
            raise ArithmeticError()
        self.assertEqual(deleted, [name])
        self.assertEqual(rt.listing.call_count, 2)
