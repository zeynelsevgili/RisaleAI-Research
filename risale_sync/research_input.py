"""Independent research examples. Local speech synthesis, no recorded voices."""

import ctypes as C
import subprocess
from pathlib import Path

from baslat import require

TEXT = {
    "tr": [
        "Çocuklar sabah erkenden kütüphaneye gittiler.",
        "Masada üç kitap ve küçük bir defter vardı.",
        "Öğleden sonra yağmur başladı.",
        "Akşam eve dönerken gökyüzünde bir gökkuşağı gördüler.",
    ],
    "en": [
        "The children went to the library early in the morning.",
        "There were three books and a small notebook on the table.",
        "It started to rain in the afternoon.",
        "On their way home in the evening they saw a rainbow in the sky.",
    ],
    "de": [
        "Die Kinder gingen am frühen Morgen in die Bibliothek.",
        "Auf dem Tisch lagen drei Bücher und ein kleines Heft.",
        "Am Nachmittag fing es an zu regnen.",
        "Auf dem Heimweg sahen sie am Abend einen Regenbogen am Himmel.",
    ],
}


def speech():
    import espeakng_loader as loader

    lib = C.CDLL(str(loader.get_library_path()))
    chunks = []

    @C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)
    def callback(samples, n, events):
        if samples and n:
            chunks.append(C.string_at(samples, 2 * n))
        return 0

    rate = lib.espeak_Initialize(
        2, 0, str(Path(loader.get_data_path()).parent).encode(), 0
    )
    require(rate > 0, "speech initialization")
    lib.espeak_SetSynthCallback(callback)
    out = {}
    for lang, lines in TEXT.items():
        chunks.clear()
        require(lib.espeak_SetVoiceByName(lang.encode()) == 0, "voice")
        text = " ".join(lines).encode()
        require(
            lib.espeak_Synth(text, len(text) + 1, 0, 1, 0, 1, None, None) == 0, "speech"
        )
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(rate),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=b"".join(chunks),
            capture_output=True,
            check=True,
        ).stdout
        require(32000 < len(raw) < 32000 * 60, "invalid duration")
        out[lang] = raw
    return out


def read_passages(blob, approval, selection):
    """Only read inventory, structure, access metadata and selected corpus rows."""
    import csv
    import gzip
    import hashlib
    import io
    import json
    from zipfile import ZipFile

    from suite_catalog import digest

    (entry,) = [
        x
        for x in approval["preflight"]["inventory_only"]
        if x["name"] == "RisaleAI_Colab_Metin.zip"
    ]
    sha = hashlib.sha256(blob).hexdigest()
    require(
        len(blob) == entry["bytes"] == 4130430 and sha == entry["sha256"],
        "archive mismatch",
    )
    root = "RisaleAI_Colab_ProPlus/01_METIN_ESLESTIRME/"
    with ZipFile(io.BytesIO(blob)) as z:
        require(len(z.namelist()) == len(z.NameToInfo) and z.testzip() is None, "zip")

        def read(path):
            return z.read(root + path)

        inventory = list(
            csv.DictReader(
                read("outputs/inventory.csv").decode("utf-8-sig").splitlines()
            )
        )
        access = json.loads(read("data/metadata/access.json"))
        sides = {}
        for lang in ("tr", "en", "de"):
            if lang not in selection:
                continue
            try:
                s = selection[lang]
                (book,) = [r for r in inventory if r["edition"] == s["edition"]]
                num = book["bookId"].split(":")[-1]
                require(
                    num.isdigit()
                    and book["lang"] == lang
                    and book["work"] == s["work"]
                    and book["title"] == s["title"]
                    and book["edition"].endswith("-" + book["sourceSha256"][:16]),
                    "book",
                )
                structure = json.loads(read("data/structure/" + num + ".json"))
                (section,) = [
                    v
                    for v in structure["sections"]
                    if v["title"] == s["heading"] and v["page"] == s["first"][0]
                ]
                require(structure["editionId"] == book["edition"], "structure")
                with gzip.GzipFile(
                    fileobj=io.BytesIO(read("data/corpus/" + num + ".jsonl.gz"))
                ) as stream:
                    side = passage(map(json.loads, stream), s, section["sectionId"])
                side["identity"] = digest([sha, s, side])
                sides[lang] = side
            except (KeyError, ValueError, TypeError, OSError):
                continue
    require("tr" in sides and len(sides) > 1, "no valid direction")
    return {"archive": sha, "sides": sides, "access": access}


def passage(records, s, section):
    rows = []
    for r in records:
        pos = [r["page"], r["paragraph"]]
        if s["first"] <= pos <= s["last"]:
            require(
                r["paragraphId"] == f"{s['edition']}:p{pos[0]}:b{pos[1]}"
                and r["sectionId"] == section,
                "edition or section",
            )
            rows.append(r)
    positions = [[r["page"], r["paragraph"]] for r in rows]
    require(
        positions
        and positions[0] == s["first"]
        and positions[-1] == s["last"]
        and positions == sorted(positions)
        and len(set(map(tuple, positions))) == len(rows),
        "bounds",
    )
    units = []
    notes = []
    for r, pos in zip(rows, positions, strict=True):
        text = r["text"]
        if not text.strip():
            continue
        note = text.strip().startswith("{") and text.strip().endswith("}")
        spans = r["sentences"]
        require(
            "".join(text.split())
            == "".join("".join(text[a:b].split()) for a, b in spans),
            "spans",
        )
        prev = 0
        for i, (a, b) in enumerate(spans):
            require(prev <= a < b <= len(text), "offset")
            prev = b
            loc = {
                "edition": s["edition"],
                "page": pos[0],
                "paragraph": pos[1],
                "utf16": [len(text[:v].encode("utf-16-le")) // 2 for v in (a, b)],
            }
            item = {"text": text[a:b], "parts": [loc], "paragraph": r["paragraphId"]}
            if note:
                notes.append(item)
            elif units and (
                (not i and pos in s.get("continuations", []))
                or units[-1]["text"].endswith("(A.S.)")
            ):
                units[-1]["text"] += " " + item["text"]
                units[-1]["parts"].append(loc)
            else:
                units.append(item)
    require(units, "empty")
    return {
        "edition": s["edition"],
        "work": s["work"],
        "section": "first-word",
        "units": units,
        "notes": notes,
        "raw": len(rows),
        "nonempty": sum(bool(r["text"].strip()) for r in rows),
    }
