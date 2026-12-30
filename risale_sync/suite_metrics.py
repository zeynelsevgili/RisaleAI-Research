"""Scoring consumes sealed predictions. Missing responses stay in the denominator."""

import random

import numpy as np

from baslat import require
from olcum import joint, ratio, timing
from suite_catalog import digest
from suite_text import evaluate


def paired_interval(pairs):
    if len(pairs) < 3:
        return None
    rng = random.Random(42)
    means = [np.mean(rng.choices(pairs, k=len(pairs))) for _ in range(2000)]
    return np.percentile(means, [2.5, 97.5]).tolist()


def audio_scores(ref, rows):
    lookup = {x["occurrence_id"]: x for x in rows}
    require(len(lookup) == len(rows), "duplicate")
    aligned = []
    for truth in ref:
        r = lookup.get(truth["occurrence_id"])
        aligned.append(r if r and r["word_id"] == truth["word_id"] else None)
    scores = {
        field: timing(
            [t[field] for t in ref], [r[field] if r else None for r in aligned]
        )
        for field in ("start_ms", "end_ms")
    }
    hits = sum(r is not None for r in aligned)
    return dict(
        scores,
        correct=hits,
        total=len(ref),
        position=ratio(hits, len(ref)),
        extra=len(rows) - hits,
    )


def joint_scores(pairs):
    return joint([a for a, b in pairs], [b for a, b in pairs])


def separation(parts):
    seen = {}
    for split, groups in parts.items():
        for group in groups:
            require(group and seen.setdefault(group, split) == split, "split leakage")


def technical(outputs, seal):
    require(digest(outputs) == seal, "predictions changed")
    checks = {}
    for key, out in outputs.items():
        payload = out["payload"]
        if key[0] == "T":
            links = payload["groups"]["en-de"]["sentence"]
            pred = {i: b for a, b in links for i in a}
            checks[key] = evaluate(pred, {i: [[i]] for i in range(4)})
        elif key[0] == "A":
            checks[key] = {
                "events": sum(map(len, payload["tracks"].values())),
                "human": audio_scores([], []),
            }
        else:
            checks[key] = {
                "directions": len(payload["routes"]),
                "human": joint_scores([]),
            }
    return checks
