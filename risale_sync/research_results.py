"""Derive experiment evidence only from actual outputs. No label-based choices."""

from itertools import permutations

import numpy as np

from baslat import require
from research_input import TEXT
from suite_catalog import catalog, digest
from suite_panels import resolve, seek
from suite_text import align, coordinates, route


def edition(lang):
    rows = []
    for i, text in enumerate(TEXT[lang]):
        _, spans = coordinates(text)
        rows.append(
            {
                "text": text,
                "paragraph": i // 2,
                "id": i,
                "utf16": [0, len(text.encode("utf-16-le")) // 2],
                "mapping": spans,
            }
        )
    return {
        "edition": lang + "-" + digest(rows),
        "work": "independent-library",
        "section": "01",
        "units": rows,
    }


def texts(spec, data):
    matrix = np.array(data["vectors"], dtype=np.float32)
    require(
        matrix.ndim == 2
        and len(matrix) == sum(map(len, TEXT.values()))
        and data["device"].startswith("cuda"),
        "embedding",
    )
    vectors = {}
    offset = 0
    for lines in TEXT.values():
        for s in lines:
            vectors[spec["prefix"] + coordinates(s)[0]] = matrix[offset]
            offset += 1
    cache = {}

    def encode(sentences, params):
        return [vectors[x] for x in sentences]

    return {
        a + "-" + b: align(edition(a), edition(b), spec, cache, encode)
        for a, b in permutations(TEXT, 2)
    }


def audio_rows(key, jobs):
    data = jobs.get(
        "A01"
        if key in ("A01", "A02")
        else key
        if key in ("A03", "A04", "A05")
        else "A03",
        {},
    )
    result = {}
    for lang, t in data.get("tracks", {}).items():
        linked = {int(k): int(v) for k, v in t["links"].items()}
        words = {k: (a, b) for k, a, b, p in t["dtw"]}
        if key == "A01":
            words = {k: t["asr"][v][1:3] for k, v in linked.items()}
        if key in ("A06", "A07", "A08"):
            ctc = jobs.get("C" + lang, {}).get("ctc")
            if not ctc:
                continue
            if key == "A06":
                heard = {i: (a, b) for i, a, b in ctc["heard"]}
                words = {k: heard[v] for k, v in linked.items() if v in heard}
            if key == "A07":
                words = {k: (a, b) for k, a, b in ctc["source"] if k in linked}
            if key == "A08":
                fixed = {k: (a, b) for k, a, b in ctc.get("hybrid", [])}
                for k, a, b, p in t["dtw"]:
                    if p < 0.8:
                        if (
                            k in fixed
                            and max(abs(a - fixed[k][0]), abs(b - fixed[k][1])) <= 250
                        ):
                            words[k] = fixed[k]
                        else:
                            words.pop(k, None)
        rows = []
        for k, (a, b) in sorted(words.items()):
            if a < 0 or b <= a or rows and a < rows[-1]["end_ms"]:
                continue
            rows.append(
                {"word_id": k, "start_ms": a, "end_ms": b, "occurrence_id": str(k)}
            )
        if rows:
            result[lang] = rows
    return result


def panels(spec, groups, tracks):
    def target(direction, level, index):
        return next(
            (right for left, right in groups[direction][level] if index in left), []
        )

    out = {}
    for a, b in permutations(TEXT, 2):
        if a not in tracks or (spec["method"] != "D" and "tr" in (a, b)):
            continue
        indices = [i for i, s in enumerate(TEXT[a]) for _ in s.split()]
        links = {}
        levels = []
        for row in tracks[a]:
            k = row["word_id"]
            i = indices[k]
            paths = {}
            for level in ("sentence", "paragraph"):
                paths[level] = (
                    target(a + "-" + b, level, i),
                    target(a + "-tr", level, i) if a != "tr" else [],
                    {j: target("tr-" + b, level, j) for j in range(len(TEXT["tr"]))}
                    if b != "tr"
                    else {},
                    True,
                )
            granularity, match = resolve(spec, paths, a, b)
            links[k] = match
            levels.append(granularity)
        first = {}
        for row in tracks[a]:
            index = indices[row["word_id"]]
            first.setdefault(index if spec["level"] == "sentence" else index // 2, row)
        out[a + "-" + b] = {
            "links": links,
            "levels": levels,
            "touches": [
                seek(i, list(first.values()), links) for i in range(len(TEXT[b]))
            ],
            "audio_version": digest(tracks[a]),
            "text_version": digest(groups),
        }
    return out


def compare(groups):
    out = {}
    for a, b in (("en", "de"), ("de", "en")):
        for level in ("sentence", "paragraph"):

            def matches(x, y, level=level):
                return {
                    k: right for left, right in groups[x + "-" + y][level] for k in left
                }

            direct, first, second = matches(a, b), matches(a, "tr"), matches("tr", b)
            out[a + "-" + b + "-" + level] = {
                method: [
                    route(method, direct.get(i, []), first.get(i, []), second)
                    for i in range(len(TEXT[a]))
                ]
                for method in "DTU"
            }
    return out


def evaluate(jobs):
    evidence = {}
    rows = {}
    for key, spec in catalog().items():
        dep = (
            f"T{int(key[1:]) - (1 - int(key[1:]) % 2):02}"
            if key.startswith("T")
            else "A01"
            if key == "A02"
            else "A03"
            if key in ("A06", "A07", "A08")
            else key
        )
        base = jobs.get(dep, {})
        payload = {}
        if key.startswith("T") and base.get("status") == "DONE":
            payload = texts(spec, base)
        elif key.startswith("A"):
            payload = audio_rows(key, jobs)
        elif key.startswith("M"):
            source = next(
                (k for k in ("T02", "T04", "T06", "T08") if evidence.get(k)), None
            )
            track = next(
                (k for k in ("A03", "A01", "A02", "A04", "A05") if evidence.get(k)),
                None,
            )
            if source and track:
                payload = panels(spec, evidence[source], evidence[track])
                dep = source + "+" + track
        evidence[key] = payload
        count = sum(
            len(x["sentence"])
            if key.startswith("T")
            else len(x["links"])
            if key.startswith("M")
            else len(x)
            for x in payload.values()
        )
        if key.startswith("A"):
            total = sum(len(line.split()) for lines in TEXT.values() for line in lines)
            linked = count
        elif key.startswith("T"):
            total = 2 * sum(map(len, TEXT.values()))
            linked = sum(
                len({i for left, right in group["sentence"] if right for i in left})
                for group in payload.values()
            )
        else:
            total = count
            linked = sum(
                bool(v) for group in payload.values() for v in group["links"].values()
            )
        rows[key] = {
            "id": key,
            "model": spec.get("model", dep),
            "method": spec["method"] + " " + spec.get("level", ""),
            "dependency": dep,
            "status": (
                "PARTIAL"
                if key.startswith("A") and len(payload) < len(TEXT)
                else "DONE"
            )
            if payload
            else "BLOCKED",
            "reason": "INDEPENDENT_ONLY"
            if payload
            else base.get("error", "MISSING_DEPENDENCY"),
            "units": count,
            "groups": len(payload),
            "correct": None,
            "wrong": None,
            "blank": total - linked if payload else None,
            "coverage": linked / total if payload and total else None,
            "timing_error": None,
            "joint_accuracy": None,
            "gpu_seconds": base.get("inference_s") if key == dep else None,
            "cu": None,
        }
    return rows, evidence
