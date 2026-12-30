"""Independent forward and reverse alignment. Reference answers are never inputs."""

import unicodedata as ud

import numpy as np

from baslat import T, load_at, require
from suite_catalog import digest

flow = load_at(T / "src/flow.py", "sync_flow")


def coordinates(text):
    pieces = []
    mapping = []
    offset = 0
    for char in text:
        end = offset + len(char.encode("utf-16-le")) // 2
        if ud.combining(char) and pieces:
            pieces[-1] += char
            mapping[-1] = (mapping[-1][0], end)
        else:
            pieces.append(char)
            mapping.append((offset, end))
        offset = end
    chars = []
    spans = []
    for token, span in zip(pieces, mapping, strict=True):
        for c in ud.normalize("NFKC", token).translate(flow.TRANS).casefold():
            if c.isspace():
                if not chars:
                    continue
                if chars[-1] == " ":
                    spans[-1] = (spans[-1][0], span[1])
                    continue
                c = " "
            chars.append(c)
            spans.append(span)
    if chars and chars[-1] == " ":
        chars.pop()
        spans.pop()
    return "".join(chars), spans


def grouped(x, y, spec):
    cfg = {
        "band": spec["band"],
        "mergePenalty": spec["penalty"],
        "strategy": spec["method"],
    }
    return [
        (list(range(int(i), int(u))), list(range(int(j), int(v))))
        for i, u, j, v, _ in flow.align(x, y, cfg, spec["threshold"])
    ]


def align(left, right, spec, cache, encoder):
    require(
        left["work"] == right["work"]
        and left["section"] == right["section"]
        and left["edition"] != right["edition"],
        "edition",
    )

    def embed(side):
        key = digest(
            [side, spec["model"], spec["revision"], spec["prefix"], spec["max_tokens"]]
        )
        if key not in cache:
            texts = [spec["prefix"] + coordinates(u["text"])[0] for u in side["units"]]
            x = np.asarray(encoder(texts, spec), dtype=np.float32)
            require(
                x.ndim == 2
                and len(x) == len(texts)
                and np.isfinite(x).all()
                and (np.linalg.norm(x, axis=1) > 0).all(),
                "vectors",
            )
            cache[key] = flow.l2(x)
        return cache[key]

    def paragraphs(side, x):
        groups = {}
        for i, u in enumerate(side["units"]):
            groups.setdefault(u["paragraph"], []).append(i)
        return list(groups.values()), flow.l2(
            np.stack([x[g].sum(0) for g in groups.values()])
        )

    x, y = embed(left), embed(right)
    a, px = paragraphs(left, x)
    b, py = paragraphs(right, y)
    result = {"paragraph": [], "sentence": []}
    for s, t in grouped(px, py, spec):
        l = [i for k in s for i in a[k]]
        r = [i for k in t for i in b[k]]
        result["paragraph"].append((l, r))
        for g, h in grouped(x[l], y[r], spec):
            result["sentence"].append(([l[k] for k in g], [r[k] for k in h]))
    return result


def route(method, direct, first, second, pivot=True):
    if method == "D":
        return direct
    if not pivot:
        return None
    via = []
    for index in first:
        if not second.get(index):
            return []
        for target in second[index]:
            if target not in via:
                via.append(target)
    return via if method == "T" or (via and direct == via) else []


def evaluate(predictions, labels):
    counts = {
        "correct": 0,
        "wrong": 0,
        "blank": 0,
        "no_match": 0,
        "false_link": 0,
        "missing_reference": 0,
        "partial": 0,
    }
    for key, allowed in labels.items():
        got = predictions.get(key, [])
        if allowed is None:
            counts["missing_reference"] += 1
        elif not allowed:
            counts["no_match"] += 1
            counts["false_link"] += bool(got)
        elif not got:
            counts["blank"] += 1
        elif got in allowed:
            counts["correct"] += 1
        else:
            counts["wrong"] += 1
            counts["partial"] += any(set(got) & set(g) for g in allowed)
    from olcum import text_scores

    return dict(
        text_scores(
            **{
                k: counts[k]
                for k in ("correct", "wrong", "blank", "no_match", "false_link")
            }
        ),
        **counts,
    )


def model_encoder(model, manifest, statistics):
    """Wrap an already verified local SentenceTransformer. Never load a repository here."""

    def encode(texts, spec):
        require(
            manifest.get("license_verified") is True
            and manifest.get("files_verified") is True
            and manifest["name"] == spec["model"]
            and spec["revision"]
            and manifest["revision"] == spec["revision"],
            "unverified weights",
        )
        limit = spec["max_tokens"]
        require(model.max_seq_length == limit, "token cap")
        tokens = model.tokenizer(texts, truncation=False, padding=False)["input_ids"]
        statistics.append(
            {"count": len(texts), "truncated": sum(len(t) > limit for t in tokens)}
        )
        return model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    return encode
