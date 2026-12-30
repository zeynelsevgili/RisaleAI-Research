"""Independent synthetic signals for adapter checks. Never used to score real work."""

import numpy as np

from baslat import require
from suite_audio import align as audio_align
from suite_catalog import catalog, digest
from suite_panels import active, resolve, seek
from suite_text import align, coordinates


def edition(lang, phrases):
    units = []
    for i, p in enumerate(phrases):
        _, mapping = coordinates(p)
        units.append(
            {
                "text": p,
                "paragraph": i // 2,
                "utf16": [0, len(p.encode("utf-16-le")) // 2],
                "reverse_map": mapping,
            }
        )
    return {
        "edition": "demo-" + lang,
        "work": "garden",
        "section": "morning",
        "units": units,
    }


def fixtures():
    return [
        edition("en", ["Dawn", "Green", "Rain", "Light"]),
        edition("de", ["Morgen", "Grün", "Regen", "Licht"]),
        edition("tr", ["Sabah", "Yeşil", "Yağmur", "Işık"]),
    ]


def examples(previous=None, checkpoint=None):
    en, de, tr = fixtures()
    dictionary = {
        u["text"].casefold(): i
        for side in (en, de, tr)
        for i, u in enumerate(side["units"])
    }
    cache = {}
    outputs = dict(previous or {})
    speech = {}
    for key, spec in catalog().items():
        if key in outputs:
            continue
        require(spec["status"] == "WAIT_INPUT", "fixture only")
        if key[0] == "T":

            def encode(texts, config):
                return np.eye(4)[
                    [dictionary[t.removeprefix(config["prefix"])] for t in texts]
                ]

            paths = {}
            for a, b in ((en, de), (de, en), (en, tr), (tr, de), (de, tr), (tr, en)):
                paths[a["edition"][-2:] + "-" + b["edition"][-2:]] = align(
                    a, b, spec, cache, encode
                )
            require(all(len(p["sentence"]) for p in paths.values()), "alignment")
            result = {
                "groups": paths,
                "editions": [digest(x) for x in (en, de, tr)],
                "truncation": None,
            }
        elif key[0] == "A":
            tracks = {}
            for side in (en, de, tr):
                book = {
                    "edition": side["edition"],
                    "work": "garden",
                    "section": "morning",
                    "language": side["edition"][-2:],
                    "tokens": [u["text"] for u in side["units"]],
                }
                record = dict(
                    book,
                    reader="fixture",
                    sha256=digest(["synthetic-frames", side["edition"]]),
                    duration_ms=2000,
                )
                size = spec["model"], book["language"]
                if size not in speech:
                    speech[size] = [
                        (w, 120 + 400 * i, 480 + 400 * i, 0.75 if i == 1 else 0.99)
                        for i, w in enumerate(book["tokens"])
                    ]

                def emissions(seq, ctc):
                    labels = list(range(1, len(seq) + 1))
                    cols = [i for i in labels for _ in range(10)]
                    if ctc:
                        cols[9::10] = [0] * len(seq)
                    return np.eye(len(seq) + 1)[cols], labels, 40, 120

                rows = audio_align(spec, record, book, speech[size], emissions)
                require(len(rows) == 4, "speech")
                tracks[book["language"]] = rows
            result = {"tracks": tracks}
        else:
            text = outputs["T02"]["payload"]["groups"]
            tracks = outputs["A03"]["payload"]["tracks"]

            def targets(direction, level, k, text=text):
                return next((g for src, g in text[direction][level] if k in src), [])

            routes = {}
            for source, target in [
                ("en", "de"),
                ("de", "en"),
                ("en", "tr"),
                ("tr", "en"),
                ("tr", "de"),
                ("de", "tr"),
            ]:
                if "tr" in (source, target) and spec["method"] != "D":
                    continue
                links = {}
                for i in range(4):
                    paths = {}
                    for level in ("sentence", "paragraph"):
                        paths[level] = (
                            targets(source + "-" + target, level, i),
                            targets(source + "-tr", level, i) if source != "tr" else [],
                            {j: targets("tr-" + target, level, j) for j in range(4)}
                            if target != "tr"
                            else {},
                            True,
                        )
                    level, group = resolve(spec, paths, source, target)
                    links[i] = group
                events = tracks[source]
                moments = [active(events, t) for t in (119, 120, 240, 519, 520, 1720)]
                routes[source + "-" + target] = {
                    "level": level,
                    "groups": links,
                    "screen": [links[e["word_id"]] if e else [] for e in moments],
                    "touch": seek(0, events, links),
                }
            result = {
                "routes": routes,
                "audio_version": digest(tracks),
                "text_version": digest(text),
            }
            require(
                all(r["screen"][1] and not r["screen"][0] for r in routes.values()),
                "panel",
            )
        outputs[key] = {
            "experiment_id": key,
            "source_edition": "demo-en",
            "unit_id": "morning",
            "level": spec.get("level", "word" if key[0] == "A" else "sentence"),
            "status": "ADAPTER_PASS",
            "reason": "SYNTHETIC_ONLY",
            "provenance": "constructed-vectors-and-emissions",
            "payload": result,
        }
        if checkpoint:
            checkpoint(key, outputs[key])
    return outputs
