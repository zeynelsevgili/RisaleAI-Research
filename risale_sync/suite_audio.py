"""Window-level inputs are precomputed emissions, not model weights."""

import itertools
import subprocess

import numpy as np

from baslat import A, load_at, require
from suite_catalog import digest

words = load_at(A / "src/words.py", "suite_words")


def windows(duration, size=60000, overlap=5000):
    require(0 <= overlap < size and duration > 0, "window")
    for lo in range(0, duration, size - overlap):
        yield lo, min(duration, lo + size)
        if lo + size >= duration:
            break


def decode_window(path, lo, hi):
    require(path.is_file() and 0 <= lo < hi <= lo + 90000, "media")
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            str(lo / 1000),
            "-i",
            str(path.resolve()),
            "-t",
            str((hi - lo) / 1000),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )
    require(0 < len(proc.stdout) <= 32 * (hi - lo), "sample count")
    return np.frombuffer(proc.stdout, dtype="<i2")


def validate_range(code, content_range, start, end, total, etag, expected, size):
    require(
        code == 206
        and 0 <= start <= end < total
        and size == end - start + 1
        and content_range == f"bytes {start}-{end}/{total}"
        and expected
        and expected.startswith('"')
        and etag == expected,
        "invalid range",
    )


def forced(emissions, labels, ctc):
    # Maximum-score monotone path. Column 0 is blank for CTC.
    states = [0] if ctc else []
    for token in labels:
        states.extend([token, 0] if ctc else [token])
    n = len(states)
    require(n > 0 and labels and np.isfinite(emissions).all(), "empty")
    last = np.full(n, -np.inf)
    last[0] = 0
    back = []
    for frame in emissions:
        nxt = np.full(n, -np.inf)
        prev = []
        for j, s in enumerate(states):
            choices = [j]
            if j:
                choices.append(j - 1)
            if ctc and j >= 2 and s and s != states[j - 2]:
                choices.append(j - 2)
            k = max(choices, key=lambda i: last[i])
            nxt[j] = last[k] + frame[s]
            prev.append(k)
        back.append(prev)
        last = nxt
    j = n - 1 if not ctc else max((n - 1, n - 2), key=lambda k: last[k])
    require(np.isfinite(last[j]), "path")
    spans = [[] for _ in labels]
    for i in reversed(range(len(back))):
        if not ctc or j % 2:
            spans[j // 2 if ctc else j].append(i)
        j = back[i][j]
    require(all(spans), "missing token")
    return [(min(s), max(s) + 1) for s in spans]


def align(spec, record, book, asr, emissions):
    require(
        all(
            record[k] and record[k] == book[k]
            for k in ("edition", "work", "language", "section")
        )
        and record["reader"],
        "edition",
    )
    source = book["tokens"]
    links = words.anchors([(w,) for w in source], asr)
    method = spec["method"]
    if not links:
        return []
    start, stop = min(links), max(links) + 1

    def refine(ctc, heard=False):
        seq = [w[0] for w in asr] if heard else source[start:stop]
        frames, labels, unit, origin = emissions(seq, ctc)
        return [
            (origin + a * unit, origin + b * unit)
            for a, b in forced(frames, labels, ctc)
        ]

    dtw = refine(False) if method in ("dtw", "hybrid") else []
    weak = {k for k, (i, _) in links.items() if asr[i][3] < spec["confidence"]}
    ctc = (
        refine(True, method == "ctc-asr")
        if method.startswith("ctc") or (method == "hybrid" and weak)
        else []
    )
    out = []
    for k, (i, conf) in sorted(links.items()):
        if method == "asr":
            a, b = asr[i][1:3]
        elif method == "ctc-asr":
            a, b = ctc[i]
        elif method == "ctc-source":
            a, b = ctc[k - start]
        else:
            a, b = dtw[k - start]
            if method == "hybrid" and k in weak:
                lo, hi = ctc[k - start]
                if max(abs(a - lo), abs(b - hi)) > 250:
                    continue
                a, b = lo, hi
        require(
            0 <= a < b <= record["duration_ms"] and (not out or a >= out[-1]["end_ms"]),
            "timestamp",
        )
        out.append(
            {
                "word_id": k,
                "start_ms": a,
                "end_ms": b,
                "confidence": conf,
                "reader": record["reader"],
                "record_digest": record["sha256"],
                "occurrence_id": f"{k}:{i}",
            }
        )
    return out


def merge(chunks):
    events = []
    for lo, hi, rows in chunks:
        for r in rows:
            a, b = r["start_ms"], r["end_ms"]
            require(lo <= a < b <= hi, "window boundary")
            score = (r["confidence"], min(a - lo, hi - b))
            same = next(
                (
                    i
                    for i, (_, x) in enumerate(events)
                    if x["word_id"] == r["word_id"]
                    and x["record_digest"] == r["record_digest"]
                    and max(x["start_ms"], a) < min(x["end_ms"], b)
                ),
                None,
            )
            if same is None:
                events.append((score, r))
            elif score > events[same][0]:
                events[same] = (score, r)
    ordered = sorted((r for _, r in events), key=lambda x: x["start_ms"])
    require(
        all(r["end_ms"] <= s["start_ms"] for r, s in itertools.pairwise(ordered)),
        "overlap",
    )
    return [dict(r, occurrence_id=f"{r['word_id']}:{i}") for i, r in enumerate(ordered)]


def process_windows(record, compute, read, save):
    chunks = []
    for lo, hi in windows(record["duration_ms"]):
        key = digest([record, lo, hi, "mono16k-v1"])
        packet = read(key)
        if packet is None:
            rows = compute(lo, hi)
            save(key, {"rows": rows, "sha": digest([key, rows])})
            packet = read(key)
        require(packet and digest([key, packet["rows"]]) == packet["sha"], "checkpoint")
        chunks.append((lo, hi, packet["rows"]))
    return merge(chunks)


def transcript(model, pcm, language, spec, approval):
    """Adapter for an already initialized local faster-whisper model, never a downloader."""
    require(
        approval.get("name") == spec["model"]
        and approval.get("revision")
        and approval["revision"] == spec["revision"]
        and all(
            approval.get(k) is True
            for k in (
                "license",
                "tokenizer",
                "features",
                "alignment_heads",
                "time_scale",
                "hashes",
            )
        ),
        "model verification",
    )
    require(
        pcm.dtype == np.int16 and pcm.ndim == 1 and 0 < len(pcm) <= 16000 * 90, "pcm"
    )
    segments, _ = model.transcribe(
        pcm.astype(np.float32) / 32768,
        language=language,
        task="transcribe",
        beam_size=spec["beam"],
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 650, "speech_pad_ms": 180},
    )
    return [
        (w.word, round(1000 * w.start), round(1000 * w.end), w.probability)
        for s in segments
        for w in (s.words or [])
        if w.start is not None and w.end is not None
    ]


def ctc_words(backend, pcm, language, segments, approved):
    from suite_catalog import CTC

    require(
        language in CTC
        and approved.get("language") == language
        and approved.get("model") == CTC[language]
        and approved.get("revision")
        and approved.get("license") is True
        and approved.get("dictionary") is True,
        "CTC unavailable",
    )
    output = backend(
        segments, pcm, interpolate_method="ignore", return_char_alignments=True
    )
    return [
        w
        for w in output["word_segments"]
        if "start" in w and "end" in w and w["end"] > w["start"]
    ]
