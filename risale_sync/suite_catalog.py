"""Closed campaign policy, versioned recipes and bounded selection rules."""

import hashlib
import json
import math
import re
from datetime import UTC, datetime

from baslat import T, encoded, require

ID = "risale-sync-suite-v1"
CFG = json.loads((T / "configs/metin.json").read_bytes())
BASE_REV = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
CTC = {
    "tr": "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish",
    "en": "facebook/wav2vec2-base-960h",
    "de": "facebook/wav2vec2-base-10k-voxpopuli-ft-de",
}
TARGETS = {
    "precision": 0.99,
    "coverage": 0.95,
    "overall": 0.95,
    "false_link": 0.01,
    "wrong_edition": 0,
    "round_trip": 0.99,
    "position": 0.98,
    "start_median": 100,
    "start_p95": 250,
    "sentence_250": 0.99,
    "joint": 0.98,
    "response_p95": 50,
    "frames_p95": 2,
    "jumps": 0,
    "offline": 1,
    "invalid": 0,
}
SPLIT = {
    "id": "independent-v1",
    "seed": 42,
    "groups": 3,
    "positive": 300,
    "negative": 100,
    "words": 300,
    "moments": 300,
    "reference": None,
    "development": "grouped",
    "holdout": "sealed",
}
DIRECTIONS = [
    "tr-en",
    "en-tr",
    "tr-de",
    "de-tr",
    "en-de",
    "de-en",
    "ar-fa",
    "fa-ar",
    "same-language-editions",
]


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def closed():
    return {
        "schema": 1,
        "campaign_id": ID,
        "mode": "synthetic_only",
        "allowed_input_ids": [],
        "allowed_operations": [],
        "approved_code_revision": None,
        "accelerators": [],
        "cu_limit_total": 0,
        "runtime_seconds_total": 0,
        "expires_at_utc": None,
        "pause": False,
        "stop": False,
        "release": False,
    }


def validate(c):
    default = closed()
    require(type(c) is dict and c.keys() == default.keys(), "schema")
    for k, v in default.items():
        if k not in (
            "mode",
            "expires_at_utc",
            "approved_code_revision",
            "cu_limit_total",
            "runtime_seconds_total",
            "allowed_input_ids",
            "allowed_operations",
            "accelerators",
        ):
            require(
                type(c[k]) is type(v) and (k in ("pause", "stop") or c[k] == v), "scope"
            )
    if c["mode"] == "synthetic_only":
        require(
            encoded(c) == encoded(dict(default, pause=c["pause"], stop=c["stop"])),
            "closed",
        )
        return
    require(
        c["mode"] == "research"
        and re.fullmatch("[a-f0-9]{40}", c["approved_code_revision"] or ""),
        "revision",
    )
    for field in ["allowed_input_ids", "allowed_operations", "accelerators"]:
        a = c[field]
        require(
            type(a) is list
            and all(
                type(x) is str and re.fullmatch("[A-Za-z0-9_-]{1,100}", x) for x in a
            )
            and len(set(a)) == len(a),
            "identifier",
        )
    require(
        set(c["accelerators"]) <= {"CPU", "T4"}
        and set(c["allowed_operations"])
        <= {"download", "cloud", "inference", "alignment", "derivatives"},
        "scope",
    )
    for k in ["cu_limit_total", "runtime_seconds_total"]:
        require(
            type(c[k]) in (int, float) and math.isfinite(c[k]) and c[k] >= 0, "budget"
        )
    require(
        isinstance(c["expires_at_utc"], str) and c["expires_at_utc"].endswith("Z"),
        "UTC",
    )
    datetime.fromisoformat(c["expires_at_utc"])


def gate(
    c,
    *,
    trusted=False,
    revision=None,
    inputs=(),
    operations=(),
    hardware=None,
    exclusive=False,
    uncertain=False,
    spent=None,
    seconds=None,
):
    validate(c)
    if c["stop"]:
        return "STOPPED"
    if c["pause"]:
        return "PAUSED"
    if (
        not trusted
        or c["mode"] != "research"
        or revision != c["approved_code_revision"]
        or not inputs
        or not operations
    ):
        return "WAIT_RIGHTS"
    if (
        not set(inputs) <= set(c["allowed_input_ids"])
        or not set(operations) <= set(c["allowed_operations"])
        or hardware not in c["accelerators"]
    ):
        return "WAIT_RIGHTS"
    if datetime.fromisoformat(c["expires_at_utc"]) <= datetime.now(UTC):
        return "WAIT_RIGHTS"
    if not exclusive or uncertain:
        return "WAIT_CAPABILITY"
    if not all(
        type(x) in (float, int) and 0 <= x < c[k]
        for x, k in [(spent, "cu_limit_total"), (seconds, "runtime_seconds_total")]
    ):
        return "WAIT_BUDGET"
    return "WAIT_REVIEW"


def catalog():
    out = {}

    def add(key, method, deps, data, metric, **kwargs):
        out[key] = dict(
            experiment_id=key,
            method=method,
            dependencies=deps,
            data=data,
            decision=metric,
            status="WAIT_INPUT",
            reason="NO_AUTHORIZED_INPUT",
            **kwargs,
        )

    for i, key in enumerate(("e5", "mini", "labse", "bge")):
        for j, method in enumerate(("chain-first", "flow")):
            model = CFG["models"][key]
            add(
                f"T{2 * i + j + 1:02}",
                method,
                ["editions", "model:" + key],
                "paragraph+sentence",
                "correct_over_all",
                model=model["name"],
                revision=model.get("revision"),
                prefix=model.get("prefix", ""),
                max_tokens=CFG["maxTokens"],
                threshold=model["threshold"],
                band=CFG["band"],
                penalty=CFG["mergePenalty"],
                normalize="L2",
            )
    for i, (size, method) in enumerate(
        zip(
            ("base", "base", "small", "medium", "large-v3", "small", "small", "small"),
            ("asr", "dtw", "dtw", "dtw", "dtw", "ctc-asr", "ctc-source", "hybrid"),
            strict=True,
        ),
        1,
    ):
        add(
            f"A{i:02}",
            method,
            ["asr:" + size]
            + (["ctc:language"] if i >= 6 else [])
            + (["A03"] if i == 8 else []),
            "edition+record+reader+window",
            "within_all",
            model="Systran/faster-whisper-" + size,
            revision=BASE_REV if size == "base" else None,
            rate=16000,
            beam=2,
            previous=False,
            vad_ms=650,
            pad_ms=180,
            window_ms=60000,
            overlap_ms=5000,
            confidence=0.8,
        )
    for i in range(6):
        add(
            f"M{i + 1:02}",
            ("D", "T", "U")[i // 2],
            ["text-version", "audio-version"] + (["turkish-pivot"] if i >= 2 else []),
            "event+passages",
            "joint_accuracy",
            level="sentence" if i % 2 else "paragraph",
        )
    return out


def select(candidates):
    valid = [
        c for c in candidates if c["passes"] and c["independent"] and not c["critical"]
    ]
    return max(
        valid,
        key=lambda c: (
            c["worst"],
            c["score"],
            c["coverage"],
            -c["latency"],
            -c["cu"],
            -c["bytes"],
        ),
        default=None,
    )


def improve(old, new):
    return (
        not new["critical"]
        and new["coverage"] >= old["coverage"]
        and (
            new["score"] - old["score"] >= 0.005
            or (
                new["score"] >= old["score"]
                and old["cu"] > 0
                and new["cu"] <= 0.90 * old["cu"]
            )
        )
    )


def next_trial(family, history):
    options = {
        "T": ["band", "threshold", "rerank"],
        "A": ["window", "vad", "selective"],
        "M": ["threshold", "level", "stability"],
    }
    if len(history) >= 3 or history[-2:] == [False, False]:
        return None
    return options[family][len(history)]
