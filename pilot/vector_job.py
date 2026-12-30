"""Sent as source to a fresh Colab kernel. No local model or data dependencies."""


def benchmark():
    import platform
    import subprocess
    import time
    from pathlib import Path

    import numpy as np
    import psutil
    import torch

    cuda = torch.cuda
    if not cuda.is_available() or cuda.get_device_name(0).split()[-1] != "T4":
        raise RuntimeError("T4 required")
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        text=True,
    )
    driver, total, free = smi.strip().split(", ")
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        platform.machine(),
    )
    hardware = {
        "gpu": cuda.get_device_name(0),
        "cuda_available": cuda.is_available(),
        "driver": driver,
        "vram_mib": int(total),
        "free_mib": int(free),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "cpu": cpu,
        "cores": psutil.cpu_count(),
        "ram": psutil.virtual_memory().total,
        "available": psutil.virtual_memory().available,
    }
    # Verify an exact, independent GPU calculation before the search.
    proof = torch.arange(1, 101, device="cuda", dtype=torch.float32)
    hardware["gpu_sum_squares"] = int((proof @ proof).item())
    del proof
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(42)

    def vectors(count):
        x = rng.standard_normal((count, 384), dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x

    db = vectors(50000)
    queries = vectors(100)
    truth = rng.choice(len(db), len(queries), replace=False)
    db[truth] = queries
    rows = []
    refs = {}
    gpu_refs = {}
    process = psutil.Process()

    def timed(fn, gpu, n):
        output = fn()
        times = []
        for _ in range(n):
            del output
            if gpu:
                cuda.synchronize()
            start = time.perf_counter_ns()
            output = fn()
            if gpu:
                cuda.synchronize()
            times.append((time.perf_counter_ns() - start) / 1e6)
        return output, times

    def measure(method):
        gpu = method.startswith("GPU")
        numpy = method.startswith("NumPy")
        if gpu:
            cuda.reset_peak_memory_stats()
        x, y = db, queries
        upload = 0.0
        if not numpy:
            if gpu:
                dtype = torch.float16 if method.endswith("16") else torch.float32
                host_x = torch.from_numpy(db).to(dtype)
                host_y = torch.from_numpy(queries).to(dtype)
                (x, y), times = timed(lambda: (host_x.cuda(), host_y.cuda()), True, 5)
                upload = float(np.mean(times))
            else:
                x, y = torch.from_numpy(db), torch.from_numpy(queries)
        for batch in (1, 100):

            def search(batch=batch):
                scores = y[:batch] @ x.T
                if numpy:
                    ids = np.argpartition(scores, -10, axis=1)[:, -10:].copy()
                    order = np.argsort(-np.take_along_axis(scores, ids, axis=1), axis=1)
                    ids = np.take_along_axis(ids, order, axis=1)
                    return scores, ids, np.take_along_axis(scores, ids, axis=1)
                vals, ids = scores.topk(10, dim=1)
                return scores, ids, vals

            (scores, ids, vals), times = timed(search, gpu, 20)
            download = 0.0
            if gpu:

                def copy(ids=ids, vals=vals):
                    return ids.cpu(), vals.cpu()

                (_, _), transfer = timed(copy, True, 5)
                download = float(np.mean(transfer))
            peak = cuda.max_memory_allocated() if gpu else 0
            if not numpy:
                scores = scores.cpu().numpy()
                ids = ids.cpu().numpy()
            if numpy:
                refs[batch] = (scores, ids)
            base, top = refs[batch]
            if method == "GPU Torch FP32":
                gpu_refs[batch] = ids.copy()
            ref = gpu_refs.get(batch, top)
            error = np.abs(base - scores)
            overlap = sum(len(set(a) & set(b)) for a, b in zip(top, ids, strict=True))
            mean = float(np.mean(times))
            rows.append(
                {
                    "method": method,
                    "batch": batch,
                    "mean_ms": mean,
                    "median_ms": float(np.median(times)),
                    "p95_ms": float(np.percentile(times, 95)),
                    "qps": batch * 1000 / mean,
                    "top1": float(np.mean(ids[:, 0] == truth[:batch])),
                    "overlap": overlap / (batch * 10),
                    "same_rank": float(np.mean(top == ids)),
                    "fp32_overlap": sum(
                        len(set(a) & set(b)) for a, b in zip(ref, ids, strict=True)
                    )
                    / (batch * 10),
                    "fp32_same_rank": float(np.mean(ref == ids)),
                    "ordered_ids": ids.tolist(),
                    "mae": float(error.mean()),
                    "max_error": float(error.max()),
                    "rss_mib": process.memory_info().rss / 2**20,
                    "gpu_peak_mib": peak / 2**20,
                    "h2d_ms": upload,
                    "d2h_ms": download,
                    "samples_ms": times,
                    "first_ids": ids[0].tolist(),
                }
            )
            del scores, ids, vals, error

    for method in ("NumPy FP32", "CPU Torch FP32", "GPU Torch FP32", "GPU Torch FP16"):
        measure(method)
    for row in rows:
        row["speedup"] = (
            next(
                x["mean_ms"]
                for x in rows
                if x["batch"] == row["batch"] and x["method"] == "CPU Torch FP32"
            )
            / row["mean_ms"]
        )
    return {
        "hardware": hardware,
        "seed": 42,
        "passages": 50000,
        "queries": 100,
        "dimensions": 384,
        "k": 10,
        "truth": truth.tolist(),
        "rows": rows,
    }
