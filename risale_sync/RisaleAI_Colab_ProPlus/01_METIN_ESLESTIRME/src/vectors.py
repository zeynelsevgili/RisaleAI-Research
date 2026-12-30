"""Reproducible model selection, CPU fallback and adaptive batched inference."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import time
import zlib

os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
                  TOKENIZERS_PARALLELISM='false')
import numpy as np
from flow import l2
from replay import digest, read, sha, check


def stable(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def atomic(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    work = path.with_name(path.name + '.part')
    work.write_bytes(payload)
    os.replace(work, path)


def save(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode())


def disk(out, mb):
    need = mb * 1024**2
    if shutil.disk_usage(out).free < need:
        raise OSError(f'Diskte en az {mb} MiB boş alan olmalı')


def hardware():
    info = dict(device="cpu", gpu=None, vramMiB=None, freeMiB=None, precision="float32", batch=8)
    try:
        import torch
        if torch.cuda.is_available():
            free, total = (int(x/1024**2) for x in torch.cuda.mem_get_info())
            dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
            batch = next(n for m, n in [(23000, 96), (13000, 48), (7000, 24), (0, 4)] if free >= m)
            info.update(device="cuda", gpu=torch.cuda.get_device_name(), freeMiB=free,
                        vramMiB=total, precision=dtype, batch=batch)
    except (ImportError, RuntimeError, OSError) as exc:
        info['detection'] = type(exc).__name__
    return info


def adaptive(chunks, predict, n, release):
    """On CUDA OOM retry the *same* chunk, never skip a passage."""
    parts, offset, failures = [], 0, 0
    while offset < len(chunks):
        current = chunks[offset:offset+n]
        try:
            values = predict(current)
        except (RuntimeError, MemoryError) as exc:
            if n == 1 or ('out of memory' not in str(exc).lower() and not isinstance(exc, MemoryError)):
                raise
            failures += 1
            n = max(1, n//2)
        else:
            check(len(values) == len(current), 'Model satır sayısı değişti')
            parts.append(np.asarray(values, dtype=np.float32))
            offset += len(current)
            continue
        release()
    return np.concatenate(parts), n, failures


class Model:
    def __init__(self, model, cfg, out, allow_download, hw, source):
        self.cfg, self.name, self.hw = cfg, model, hw
        self.spec = dict(cfg['models'][model])
        self.out = out
        self.engine, self.seconds, self.hits, self.misses, self.oom = None, 0., 0, 0, 0
        self.batch, self.network = hw['batch'], allow_download
        self.id = dict(model=model, version=cfg['version'], spec=self.spec)
        if 'matrix' in self.spec:
            self.id['encoder'] = read(source/'experiments/models.json')[self.spec['matrix']]
        if 'name' in self.spec:
            repo = self.spec['name']
            lock = out/'models'/f'{model}-revision.json'
            if 'revision' not in self.spec:
                if lock.exists():
                    state = read(lock)
                    check(state['name'] == repo, "Model kimliği değişti")
                    revision = state['revision']
                else:
                    check(allow_download, "İlk indirme için --allow-download gerekli")
                    from huggingface_hub import HfApi
                    revision = HfApi().model_info(repo, token=False).sha
                    save(lock, dict(name=repo, revision=revision))
                self.spec['revision'] = revision
            check(re.fullmatch('[0-9a-f]{40}', self.spec['revision']), 'Model sürümü')
            self.id.update(precision=hw['precision'], tokens=cfg['maxTokens'],
                           libraries={s: importlib.metadata.version(s) for s in
                                      ('sentence-transformers', 'transformers', 'torch')})

    def load(self):
        if self.engine is not None:
            return
        from sentence_transformers import SentenceTransformer, CrossEncoder
        import torch
        rerank = self.name == 'rerank'
        constructor = CrossEncoder if rerank else SentenceTransformer
        params = dict(revision=self.spec['revision'], device=self.hw['device'], token=False,
                      local_files_only=not self.network, trust_remote_code=False,
                      cache_folder=str(self.out/'models'), model_kwargs=dict(
                          torch_dtype=getattr(torch, self.hw['precision'])))
        disk(self.out, self.cfg['diskMinimumMiB'] + (3000 if self.network else 0))
        self.engine = constructor(self.spec['name'], **params)
        if rerank:
            self.engine.max_length = min(self.cfg['maxTokens'] * 2, self.engine.max_length or 512)
        else:
            self.engine.max_seq_length = min(self.cfg['maxTokens'], self.engine.max_seq_length)

    def infer(self, texts):
        if not texts:
            return np.empty((0, 1), dtype=np.float32)
        import torch
        self.load()
        enc = self.engine
        rerank = self.name == 'rerank'
        def predict(batch):
            with torch.inference_mode():
                if rerank:
                    return enc.predict(batch, batch_size=len(batch), show_progress_bar=False,
                                       activation_fn=torch.nn.Sigmoid(),
                                       convert_to_tensor=True).float().cpu().numpy().reshape(-1)
                # Float32 conversion before moving bfloat16 embeddings to NumPy.
                return enc.encode(batch, batch_size=len(batch), show_progress_bar=False,
                                  normalize_embeddings=True, convert_to_tensor=True).float().cpu().numpy()
        started = time.monotonic()
        groups, chunks = [], []
        if rerank:
            chunks = texts
        else:
            # Split long strings without losing their tails or modifying original coordinates.
            prefix = self.spec.get('prefix', '')
            maximum = enc.max_seq_length
            def append_piece(t):
                if len(enc.tokenizer.encode(prefix+t, truncation=False)) <= maximum:
                    chunks.append(prefix+t)
                    return
                check(len(t) > 1, 'Tokenizer sınırı')
                pivot = t.rfind(' ', len(t)//3, 2*len(t)//3)
                pivot = pivot if pivot > 0 else len(t)//2
                append_piece(t[:pivot])
                append_piece(t[pivot:])
            for text in texts:
                groups.append(len(chunks))
                append_piece(text)
        result, self.batch, count = adaptive(chunks, predict, self.batch, torch.cuda.empty_cache)
        self.oom += count
        self.seconds += time.monotonic() - started
        check(np.isfinite(result).all(), 'Model sonlu olmayan değer üretti')
        if rerank:
            return result
        return l2(np.add.reduceat(result, groups, axis=0))

    def compute(self, texts):
        if self.name == 'hash':
            result = np.zeros((len(texts), 512), np.float32)
            for row, text in zip(result, texts):
                s = ' ' + text + ' '
                for i in range(len(s)-2):
                    code = zlib.crc32(s[i:i+3].encode())
                    row[code % 512] += 1 if code & 512 else -1
            return l2(result)
        return self.infer(texts)

    def encode(self, texts):
        signature = stable([self.id, texts])
        file = self.out/'vectors'/f'{signature}.npy'
        stamp = file.with_suffix('.sha256')
        if file.exists() and stamp.exists() and digest(file) == stamp.read_text('ascii'):
            data = np.load(file, allow_pickle=False)
            check(data.ndim == 2 and len(data) == len(texts) and np.isfinite(data).all(),
                  "Vektör önbelleği bozuk")
            self.hits += 1
            return data
        disk(self.out, self.cfg['diskMinimumMiB'])
        data = self.compute(texts)
        self.misses += 1
        file.parent.mkdir(exist_ok=True)
        work = file.with_suffix('.part')
        with work.open('wb') as fp:
            np.save(fp, data, allow_pickle=False)
        os.replace(work, file)
        atomic(stamp, digest(file).encode())
        return data

