import traceback
import uuid
from pathlib import Path

from .auth import colab
from .drive import save
from .jupyter import Jupyter
from .mcp import MCP
from .runtime import Runtime
from .work import DATA, code, verify


def attempt(label, func, *args):
    try:
        return func(*args)
    except Exception as e:  # noqa: BLE001 - isolate independent probes without logging secrets
        print(
            label,
            "FAIL",
            type(e).__name__,
            traceback.extract_tb(e.__traceback__)[-1].lineno,
            getattr(e, "status_code", None),
        )
        return None


def collect(route, output, j):
    raw = attempt("download " + route, j.download, route) if j else None
    line = next(
        (s[4:].encode() for s in (output or "").splitlines() if s.startswith("P03=")),
        None,
    )
    if not line:
        raise ValueError("missing execution response")
    if raw is not None and raw != line:
        raise ValueError("transfer mismatch")
    if raw is None:
        verify(line, route)
        print(route, "verified stdout only")
        return None
    print(route, "stdout and download match")
    verify(raw, route)
    return raw


def main():
    h = colab()
    rt = Runtime(h)
    client = MCP(h)
    results = {}
    with rt.cpu() as (name, info):
        j = attempt("connect", Jupyter, info)
        uploaded = False
        get_ok = None
        if j:
            get_ok = attempt("GET", j.req, "/api/contents/content?content=0")
            attempt("PUT", j.upload, DATA)
            uploaded = attempt("input", j.download, "input") == DATA
            print("input exact", uploaded)
            output = attempt("WebSocket", j.execute, code("jupyter", uploaded))
            results["jupyter"] = attempt("direct result", collect, "jupyter", output, j)

        def remote():
            with client.session(name) as sess:
                output = attempt(
                    "execute_code", client.execute, sess, code("mcp", uploaded)
                )
                results["mcp"] = attempt("mcp result", collect, "mcp", output, j)

            return True

        session_ok = attempt("MCP", remote)
    after = attempt("CU", rt.cu)
    if after is not None:
        print("CU delta", round(rt.before - after, 8))
    raw = results.get("mcp") or results.get("jupyter")
    if not raw:
        raise ValueError("no verified file")
    path = Path("pilot03-" + uuid.uuid4().hex + ".json")
    with path.open("xb") as f:
        f.write(raw)
    print("local", path)
    save(path.read_bytes())
    if (
        not all(results.get(k) for k in ("mcp", "jupyter"))
        or not uploaded
        or not session_ok
        or get_ok is None
        or after is None
    ):
        raise RuntimeError("partial")


if __name__ == "__main__":
    import sys

    sys.excepthook = lambda t, v, b: print(
        "fatal",
        t.__name__,
        [(Path(x.filename).name, x.lineno) for x in traceback.extract_tb(b)[-4:]],
        getattr(getattr(v, "response", None), "status_code", None),
    )
    main()
