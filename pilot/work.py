import hashlib
import json
import math
import struct
from functools import lru_cache

INPUT = {"metin": "İstanbul, ığüşöç — ŞÜKRÜ", "n": 1024}
DATA = json.dumps(INPUT, ensure_ascii=False).encode()


def code(route, uploaded):
    # Distinct paths make the two kernel executions independent.
    pre = "" if uploaded else f"Path('/content/{route}-in.json').write_bytes({DATA!r})"
    src = "input" if uploaded else route + "-in"
    return f"""
from pathlib import Path
import time,json,platform,psutil,numpy as np,hashlib
{pre}
d=json.loads(Path('/content/{src}.json').read_bytes())
n=d['n']
i=np.arange(n)
a=((i[:,None]%13)+(i[None,:]%5)).astype('float64')
b=((i[:,None]%7)-(i[None,:]%11)).astype('float64')
start=time.perf_counter()
c=a@b
duration=time.perf_counter()-start
model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.machine())
out=dict(route='{route}',data=d,python=platform.python_version(),numpy=np.__version__,cpu=model,cores=psutil.cpu_count(),available=psutil.virtual_memory().available,seconds=duration,digest=hashlib.sha256(c.astype('<f8').tobytes()).hexdigest())
path=Path('/content/{route}.json')
path.write_text(json.dumps(out,ensure_ascii=False),encoding='utf-8')
print('P03='+path.read_text(encoding='utf-8'))
"""


@lru_cache
def expected():
    # Exact integer dot products for all 13 x 11 distinct row/column pairs.
    rows = []
    for i in range(13):
        vals = [sum((i + k % 5) * (k % 7 - j) for k in range(1024)) for j in range(11)]
        rows.append(struct.pack("<1024d", *(vals * 94)[:1024]))
    return hashlib.sha256(b"".join(rows[i % 13] for i in range(1024))).hexdigest()


def verify(raw, route):
    obj = json.loads(raw)
    if (
        obj["route"] != route
        or obj["data"] != INPUT
        or obj["digest"] != expected()
        or not math.isfinite(obj["seconds"])
        or obj["seconds"] <= 0
        or obj["available"] <= 0
        or not obj["cpu"]
    ):
        raise ValueError("verification")
    print(
        route,
        "verified",
        *[obj[k] for k in ("python", "numpy", "cpu", "cores", "available", "seconds")],
    )
    return obj
