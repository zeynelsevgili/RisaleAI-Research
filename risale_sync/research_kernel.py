"""Colab entry point. Only explicitly supplied inputs, no local credentials."""

import gc
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import requests


def check(condition, code):
    if not condition:
        raise ValueError(code)


def metadata(model, revision):
    suffix = "/revision/" + revision if revision else ""
    r = requests.get(
        "https://huggingface.co/api/models/" + model + suffix,
        params={"blobs": "true"},
        timeout=25,
    )
    r.raise_for_status()
    data = r.json()
    rev = data["sha"]
    check(
        re.fullmatch("[0-9a-f]{40}", rev) and (not revision or rev == revision),
        "revision",
    )
    license = (data.get("cardData") or {}).get("license")
    if not license:
        license = next(
            (
                s.split(":", 1)[1]
                for s in data.get("tags", [])
                if s.startswith("license:")
            ),
            None,
        )
    check(
        license in ("mit", "apache-2.0", "bsd-3-clause", "cc-by-4.0", "cc-by-nc-4.0"),
        "license",
    )
    return rev, license, data["siblings"]


def snapshot(model, rev, files, kind):
    dest = Path("/content/weights") / rev
    dest.mkdir(parents=True, exist_ok=True)
    names = {f["rfilename"] for f in files}
    for entry in files:
        name = entry["rfilename"]
        if "/" in name or not re.fullmatch(r"[a-zA-Z0-9_.-]+", name):
            continue
        if name not in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.bin",
            "sentencepiece.bpe.model",
            "spiece.model",
            "tokenizer.model",
            "vocab.txt",
            "vocabulary.txt",
            "merges.txt",
            "tokenizer.json",
            "vocab.json",
            "vocabulary.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "config.json",
            "preprocessor_config.json",
            "generation_config.json",
            "processor_config.json",
            "normalizer.json",
        ):
            continue
        if name == "pytorch_model.bin" and "model.safetensors" in names:
            continue
        path = dest / name
        if path.exists():
            continue
        size = entry["size"]
        check(size > 0 and size < 5_000_000_000, "size")
        hasher = (
            hashlib.sha256()
            if entry.get("lfs")
            else hashlib.sha1(f"blob {size}\0".encode())
        )
        expected = entry["lfs"]["sha256"] if entry.get("lfs") else entry["blobId"]
        for i in range(3):
            try:
                h = hasher.copy()
                with requests.get(
                    f"https://huggingface.co/{model}/resolve/{rev}/{name}",
                    stream=True,
                    timeout=(10, 45),
                ) as r:
                    r.raise_for_status()
                    with path.with_suffix(".partial").open("wb") as out:
                        for b in r.iter_content(1024 * 1024):
                            out.write(b)
                            h.update(b)
                check(
                    h.hexdigest() == expected
                    and path.with_suffix(".partial").stat().st_size == size,
                    "hash",
                )
                path.with_suffix(".partial").replace(path)
                break
            except requests.RequestException as exc:
                status = getattr(exc.response, "status_code", 0)
                if i >= 2 or status not in (0, 429, 500, 502, 503, 504):
                    raise
                time.sleep(
                    max(
                        2**i,
                        int(exc.response.headers.get("Retry-After", 0))
                        if exc.response is not None
                        else 0,
                    )
                )
    return str(dest)


def embed(path, params):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = (
        AutoModel.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, weights_only=True
        )
        .eval()
        .cuda()
    )
    texts = [params["prefix"] + s for lines in job["text"].values() for s in lines]
    if job.get("passage"):
        check(params["revision"] and texts and all(texts), "inputs")
    batches = []
    for start in range(0, len(texts), 16):
        batches.append(pool(tok, model, texts[start : start + 16], params))
    vectors = np.concatenate(batches)
    check(np.isfinite(vectors).all(), "nonfinite")
    if job.get("passage"):
        target = Path(params["vector_id"] + ".npy")
        np.save(target, vectors, allow_pickle=False)
        return {
            "vector_id": params["vector_id"],
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "shape": list(vectors.shape),
            "device": str(model.device),
        }
    return {
        "vectors": vectors.round(7).tolist(),
        "shape": list(vectors.shape),
        "device": str(model.device),
    }


def pool(tok, model, texts, params):
    data = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=params["max_tokens"],
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        output = model(**data)
        if "LaBSE" in params["model"]:
            x = output.pooler_output
        elif "bge" in params["model"]:
            x = output.last_hidden_state[:, 0]
        else:
            mask = data.attention_mask[:, :, None]
            x = (output.last_hidden_state * mask).sum(1) / mask.sum(1)
        vectors = torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()
    return vectors


def transcribe(path, key):
    from difflib import SequenceMatcher

    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    model = WhisperModel(
        path, device="cuda", compute_type="float16", local_files_only=True
    )
    tracks = {}
    for lang, lines in job["text"].items():
        pcm = audio(lang)
        segments, _ = model.transcribe(
            pcm,
            language=lang,
            word_timestamps=True,
            beam_size=2,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 650, "speech_pad_ms": 180},
        )
        norm = lambda w: re.sub(r"[^\w]", "", w.casefold())
        heard = [
            (
                w.word.strip(),
                round(1000 * w.start),
                round(1000 * w.end),
                float(w.probability),
            )
            for seg in segments
            for w in (seg.words or [])
            if norm(w.word)
        ]
        tokens = " ".join(lines).split()
        links = {}
        for a, b, n in SequenceMatcher(
            None, list(map(norm, tokens)), [norm(x[0]) for x in heard], autojunk=False
        ).get_matching_blocks():
            for i in range(n):
                links[a + i] = b + i
        track = {
            "asr": heard,
            "links": links,
            "dtw": [],
            "rate": model.tokens_per_second,
            "mels": model.feature_extractor.mel_filters.shape[0],
        }
        tracks[lang] = track
        if len(links) < 2:
            continue
        try:
            tokenizer = Tokenizer(
                model.hf_tokenizer, True, task="transcribe", language=lang
            )
            ids = [tokenizer.encode(" " + t) for t in tokens]
            features = model.feature_extractor(pcm)[:, :-1]
            encoded = model.encode(np.stack([pad_or_trim(features)]))
            alignment = model.model.align(
                encoded,
                tokenizer.sot_sequence,
                [[x for word in ids for x in word]],
                [features.shape[-1]],
            )[0]
            path_indices = np.asarray(alignment.alignments)
            jumps = np.pad(
                np.diff(path_indices[:, 0]), (1, 0), constant_values=1
            ).astype(bool)
            times = (
                np.rint(path_indices[:, 1][jumps] * 1000 / model.tokens_per_second)
                .astype(int)
                .tolist()
            )
            bounds = np.cumsum([0] + list(map(len, ids)))
            for k in sorted(links):
                a, b = bounds[k : k + 2]
                if b < len(times) and 0 <= times[a] < times[b] <= len(pcm) // 16:
                    track["dtw"].append(
                        [
                            k,
                            times[a],
                            times[b],
                            float(np.mean(alignment.text_token_probs[a:b])),
                        ]
                    )
        except Exception as exc:  # noqa: BLE001 - redact remote failures independently
            track["dtw_error"] = type(exc).__name__
    return {"tracks": tracks, "device": model.model.device}


def audio(lang):
    data = b"".join(
        p.read_bytes() for p in sorted(Path("/content").glob(lang + ".*.part"))
    )
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1"],
        input=data,
        capture_output=True,
        check=True,
    ).stdout
    check(hashlib.sha256(raw).hexdigest() == job["hashes"][lang], "audio integrity")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def ctc(path, lang):
    import whisperx

    src = (job.get("previous") or output_state["jobs"]["A03"]["tracks"])[lang]
    src["links"] = {int(k): v for k, v in src["links"].items()}
    pcm = audio(lang)
    links = sorted(map(int, src["links"]))
    check(len(links) >= 2, "anchors")
    model, meta = whisperx.load_align_model(
        language_code=lang, device="cuda", model_name=path
    )
    check(meta["language"] == lang, "language")
    words = " ".join(job["text"][lang]).split()
    results = {}
    for kind in ("heard", "source", "hybrid"):
        if kind == "heard":
            text = " ".join(x[0] for x in src["asr"])
            lo, hi = 0, len(pcm) / 16000
            offset = 0
        else:
            region = links
            if kind == "hybrid":
                weak = [k for k, _, _, p in src["dtw"] if p < 0.80]
                if not weak:
                    continue
                region = [k for k in links if min(weak) - 1 <= k <= max(weak) + 1]
                if not region:
                    continue
            offset = min(region)
            text = " ".join(words[offset : max(region) + 1])
            lo = max(0, (src["asr"][src["links"][offset]][1] - 180) / 1000)
            hi = min(
                len(pcm) / 16000,
                (src["asr"][src["links"][max(region)]][2] + 180) / 1000,
            )
        result = whisperx.align(
            [{"start": lo, "end": hi, "text": text}],
            model,
            meta,
            pcm,
            "cuda",
            interpolate_method="nearest",
            return_char_alignments=True,
        )
        results[kind] = [
            [i + offset, round(w["start"] * 1000), round(w["end"] * 1000)]
            for i, w in enumerate(result["word_segments"])
            if "start" in w and "end" in w and w["end"] > w["start"]
        ]
    return {"ctc": results, "device": "cuda"}


def report():
    tmp = Path("progress.tmp")
    tmp.write_text(json.dumps(output_state, allow_nan=False))
    tmp.replace("progress.json")


def install(pkg, modules):
    if not all(importlib.util.find_spec(x) for x in modules):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--retries",
                "2",
                "-q",
                *pkg,
            ],
            check=True,
            timeout=155,
        )


def cublas():
    import ctypes

    try:
        ctypes.CDLL("libcublas.so.12")
    except OSError:
        root = Path("/content/cu12")
        lib = root / "nvidia/cublas/lib"
        if not lib.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--retries",
                    "2",
                    "--target",
                    str(root),
                    "nvidia-cublas-cu12==12.8.4.1",
                ],
                check=True,
                timeout=150,
            )
        for name in ("libcublasLt.so.12", "libcublas.so.12"):
            ctypes.CDLL(str(lib / name), mode=ctypes.RTLD_GLOBAL)


def execute():
    global torch
    import torch

    check(
        torch.cuda.is_available() and torch.cuda.get_device_name().endswith("T4"),
        "device",
    )
    output_state.update(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    if job.get("passage"):
        check(
            set(job["models"]) <= {"T01", "T03", "T05", "T07"}
            and "tr" in job["text"]
            and len(job["text"]) >= 2,
            "text only",
        )
    report()
    for key, spec in job["models"].items():
        if key in output_state["jobs"]:
            continue
        t = time.monotonic()
        info = {}
        output_state["active"] = key
        report()
        try:
            torch.cuda.reset_peak_memory_stats()
            stage = "metadata"
            rev, license, files = metadata(spec["model"], spec.get("revision"))
            info.update(revision=rev, license=license)
            stage = "weights"
            path = snapshot(spec["model"], rev, files, key)
            info["download_s"] = time.monotonic() - t
            stage = "dependencies"
            if key.startswith("A"):
                cublas()
                install(["faster-whisper==1.2.1"], ["faster_whisper"])
            if key.startswith("C"):
                install(["--no-deps", "whisperx==3.7.4"], ["whisperx"])
                install(
                    ["pandas", "nltk", "rapidfuzz"], ["pandas", "nltk", "rapidfuzz"]
                )
            stage = "inference"
            torch.cuda.synchronize()
            begin = time.monotonic()
            result = (
                embed(path, spec)
                if key.startswith("T")
                else transcribe(path, key)
                if key.startswith("A")
                else ctc(path, key[1:])
            )
            torch.cuda.synchronize()
            info.update(
                result,
                inference_s=time.monotonic() - begin,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                status="DONE",
            )
        except Exception as exc:  # noqa: BLE001 - redact remote failures independently
            info.update(
                status="BLOCKED",
                stage=stage,
                error=type(exc).__name__,
                reason=next(
                    (
                        x
                        for x in (
                            "license",
                            "libcublas",
                            "libcudnn",
                            "anchors",
                            "punkt",
                            "torchcodec",
                            "torchaudio",
                            "pyannote",
                            "interpolate",
                            "hash",
                            "transformers",
                            "nltk",
                            "memory",
                        )
                        if x in str(exc)
                    ),
                    None,
                ),
                http=getattr(getattr(exc, "response", None), "status_code", None),
                line=next(
                    (
                        x.lineno
                        for x in reversed(traceback.extract_tb(exc.__traceback__))
                        if x.filename.endswith("research_kernel.py")
                    ),
                    0,
                ),
            )
        info["total_s"] = time.monotonic() - t
        output_state["jobs"][key] = info
        gc.collect()
        torch.cuda.empty_cache()
        report()
    output_state.update(complete=True, active=None)
    report()


if __name__ == "__main__":
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    job = json.loads(Path("request.json").read_bytes())
    output_state = {"jobs": {}, "complete": False}
    try:
        execute()
    except Exception as exc:  # noqa: BLE001 - redact remote failures independently
        output_state.update(fatal=type(exc).__name__, complete=True)
        report()
