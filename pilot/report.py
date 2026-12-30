"""Render verified Pilot 04 measurements locally. Upload only on explicit request."""

import argparse
import csv
import json
from pathlib import Path

from .drive import save
from .t4 import validate


def render(source):
    d = json.loads(source.read_bytes())
    validate(d)
    if d["sessions_left"] or d["remaining"] is None or source.stem != d["run"]:
        raise ValueError("closure or file")
    rows = d["rows"]
    csvfile = source.with_suffix(".csv")
    with csvfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[k for k, v in rows[0].items() if not isinstance(v, list)],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    h = d["hardware"]
    gpu32, gpu16 = [
        r for r in rows if r["batch"] == 100 and r["method"].startswith("GPU")
    ]
    pairs = list(zip(gpu32["ordered_ids"], gpu16["ordered_ids"], strict=True))
    changed = sum(a != b for a, b in pairs)
    sets = sum(set(a) != set(b) for a, b in pairs)
    rates = sorted({s["rate"] for s in d["usage"]})
    lines = [
        f"""# Pilot 04 • Sentetik vektör araması

Çalışma kimliği `{d["run"]}`

**50.000 pasaj ve 100 sorgu** için T4 FP16 ortalama {gpu16["mean_ms"]:.3f} ms sürdü. Aynı toplu sorguda CPU PyTorch FP32’ye göre {gpu16["speedup"]:.2f} kat hızlandı. Bu ölçüm, vektörler GPU belleğindeyken yapılan aramayı kapsıyor.

## Deney düzeni

384 boyutlu rastgele vektörler 42 tohumuyla üretildi ve L2 normları bire eşitlendi. 100 sorgunun her biri farklı ve rastgele bir pasaj konumuna aynen yerleştirildi. Kosinüs benzerliği için iç çarpım ve sıralı ilk 10 seçimi birlikte ölçüldü. Tek sorguda ilk sorgu kullanıldı. Isınma hariç 20 tekrar yapıldı. CUDA her ölçümün öncesinde ve sonrasında eşzamanlandı. Tekrarlar aynı veri üzerinde yapıldığı için P95 bu koşullardaki değişimi gösterir. Bu test gerçek Risale-i Nur metinlerinde anlam arama kalitesini ölçmez.

## Donanım

- {h["gpu"]} • VRAM toplam {h["vram_mib"]} MiB, başlangıçta boş {h["free_mib"]} MiB
- NVIDIA {h["driver"]} • PyTorch {h["torch"]} • PyTorch CUDA {h["cuda"]} • NumPy {h["numpy"]}
- CUDA erişimi {h["cuda_available"]}. GPU'da 1 ile 100 arasındaki sayıların kareleri toplamı {h["gpu_sum_squares"]} olarak doğrulandı.
- {h["cpu"]} • {h["cores"]} mantıksal CPU • RAM toplam {h["ram"] / 2**30:.2f} GiB, kullanılabilir {h["available"] / 2**30:.2f} GiB

## Arama performansı

Süreler milisaniye cinsinden tüm sorgu grubuna aittir. Hızlanma aynı gruptaki CPU PyTorch FP32 süresine göredir.

| Yöntem | Sorgu | Ortalama | Medyan | P95 | Sorgu/sn | Hızlanma |
|---|---:|---:|---:|---:|---:|---:|"""
    ]
    for r in rows:
        lines.append(
            "| {method} | {batch} | {mean_ms:.4f} | {median_ms:.4f} | {p95_ms:.4f} | {qps:.1f} | {speedup:.2f}× |".format(
                **r
            )
        )
    lines.append(f"""
## Sıralama ve sayısal fark

GPU FP16 ile GPU FP32 karşılaştırıldığında 100 sorgunun {changed} tanesinde sıralı liste, {sets} tanesinde ilk 10 kümesi değişti. İlk 10 örtüşmesi %{100 * gpu16["fp32_overlap"]:.1f}, aynı sırada kalan sonuçlar %{100 * gpu16["fp32_same_rank"]:.1f} oldu.

Aşağıdaki ilk 10 örtüşmesi ve tüm kosinüs skorlarının mutlak hataları için referans NumPy FP32’dir. Top-1, yerleştirilen doğru pasajın bulunma oranıdır.

| Yöntem | Sorgu | Top-1 | İlk 10 örtüşme | Ortalama hata | En büyük hata |
|---|---:|---:|---:|---:|---:|""")
    for r in rows:
        lines.append(
            "| {method} | {batch} | {top1:.1%} | {overlap:.1%} | {mae:.4g} | {max_error:.4g} |".format(
                **r
            )
        )
    lines.append("""
## Bellek ve aktarım

RSS, ölçüm anındaki tüm Python sürecinin yerleşik belleğidir. GPU sütunu PyTorch tarafından yöntem başlangıcından itibaren ayrılan tepe tensör belleğini gösterir. Aktarım süreleri ısınma sonrası beş tekrarın ortalamasıdır. Gidiş, tüm pasajlar ile 100 sorgunun tek seferlik yüklenmesidir. Dönüş yalnızca seçilen 10 sonucun kimliklerini ve skorlarını kapsar. Tür dönüşümü ve ağ süresi dahil değildir. CPU yöntemlerinde GPU aktarımı yapılmadı.

| Yöntem | Sorgu | RSS MiB | GPU MiB | Gidiş ms | Dönüş ms |
|---|---:|---:|---:|---:|---:|""")
    for r in rows:
        lines.append(
            "| {method} | {batch} | {rss_mib:.1f} | {gpu_peak_mib:.1f} | {h2d_ms:.4f} | {d2h_ms:.4f} |".format(
                **r
            )
        )
    lines.append(f"""
## Oturum ve tüketim

MCP oturumu silindikten sonra kalan oturum sayısı {d["sessions_left"]}. Public API kapanış kontrolünde açık runtime sayısı {d["remaining"]}. Tahsis isteğinden doğrulanmış kapanışa kadar {d["elapsed"]:.2f} saniye geçti. Ölçülen hesap tüketim hızları {", ".join(map(str, rates))} CU/saat. Anlık bakiye farkı {d["cu_delta"]:.4f} CU. Gecikmeli ücretlendirme nedeniyle nihai tüketim bu ölçümle belirlenemez.
""")
    md = source.with_suffix(".md")
    md.write_text("\n".join(lines), encoding="utf-8")
    return source, csvfile, md


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    files = render(args.source)
    if args.upload:
        for file in files:
            try:
                save(file.read_bytes(), file.name)
            except Exception as exc:  # noqa: BLE001 - redact Drive error details
                raise SystemExit(type(exc).__name__) from None
