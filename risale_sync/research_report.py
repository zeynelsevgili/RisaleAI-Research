"""Private versioned reports from verified inference records."""

import csv
import io
import json
from datetime import UTC, datetime

from baslat import encoded
from research_ledger import balance, current, recover
from research_results import compare, evaluate
from research_runner import Runtime, colab, directive, request
from research_sources import inspect
from suite_catalog import ID, digest


def table(records, keys):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for row in records:
        writer.writerow({k: "ÖLÇÜLMEDİ" if v is None else v for k, v in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def pdf(state, rows, sources):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for font, suffix in (("body", ""), ("heavy", "-Bold")):
        pdfmetrics.registerFont(
            TTFont(
                font, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf"
            )
        )
    buf = io.BytesIO()
    page = Canvas(buf, pagesize=(595, 842), invariant=True)
    page.setTitle("RisaleAI | Bağımsız çıkarım sonuçları")

    def line(y, text, x=36, size=10, bold=False, color="#183248"):
        page.setFillColor(color)
        page.setFont("heavy" if bold else "body", size)
        page.drawString(x, y, str(text))

    def header(n, title):
        line(
            797,
            "RİSALEAI   /   ARAŞTIRMA                                     "
            + state["checked"]
            + "     •     "
            + str(n)
            + " / 2",
            size=9,
            bold=True,
            color="#08756D",
        )
        line(747, title, size=22, bold=True)

    header(1, "Bağımsız model denemeleri")
    line(
        707,
        f"{state['done']} tamamlandı    •    {state['partial']} kısmi    •    {state['blocked']} bekliyor",
        size=14,
        bold=True,
    )
    line(
        674,
        "12 bağımsız cümle ve eSpeak ile üretilen üç kayıt kullanıldı (TR, EN, DE).",
    )
    line(
        654,
        "Külliyat üzerinde tamamlanan deney sayısı 0. İnsan referanslı başarı ölçülmedi.",
    )
    line(610, "Kaynak denetimi", size=15, bold=True)
    for i, (key, val) in enumerate(sources.items()):
        line(
            582 - i * 19,
            key + "     HTTP " + str(val["http"]) + "   " + val.get("status", ""),
        )
    line(436, "404 yanıtı dosyanın yokluğunu veya hak sahibinin reddini kanıtlamaz.")
    line(
        417,
        "Paket kapsamı ve resmî kullanım koşulları doğrulanamadı. İzin durumu UNKNOWN.",
    )
    line(375, "T4 kullanımı ve sınırlar", size=15, bold=True)
    for i, text in enumerate(
        [
            f"Onay {state['approved']} CU    •    Kullanılabilir {state['available']:.5f} CU",
            f"Gözlenen bakiye farkı {state['observed']:.5f} CU    •    Ayrılan {state['reserved']:.5f} CU",
            "Ayrılan tutar, her oturumda hız × süre ile görülen düşüşün büyük olanıdır.",
            "Kesin fatura tutarı ölçülmedi. Model süreleri ortak yükleme giderini içermez.",
            f"Süre {state['seconds']:.2f} / {state['limit']} sn    •    Son tarih {state['expiry']}",
            f"Doğrulanan kapanış {state['closed']}    •    Açık ortam {state['open']}",
            "Bağımsız zamanlayıcı yok. Kayıtlar sonraki yetkili çağrıda okunur.",
            "Android doğrulaması ve diğer diller bekliyor.",
            "Kod " + state["commit"][:12] + "    •    " + ID,
        ]
    ):
        line(344 - i * 25, text)
    page.showPage()
    header(2, "22 yöntemin çıktıları")
    xs = [36, 76, 223, 306, 359, 419, 485]

    def row(y, vals, bold=False):
        for x, v in zip(xs, vals):
            line(y, v, x, 8.5, bold)

    row(
        708, ["Kod", "Yöntem", "Durum", "Çıktı", "Kapsam", "GPU sn", "CU tahmini"], True
    )
    for i, r in enumerate(rows.values()):
        y = 683 - i * 24
        if i % 2 == 0:
            page.setFillColor("#ECF4F6")
            page.rect(31, y - 6, 532, 21, fill=1, stroke=0)
        name = (
            r["model"]
            .split("/")[-1]
            .replace("faster-whisper-", "")
            .replace("paraphrase-multilingual-MiniLM-L12-v2", "MiniLM")
            .replace("multilingual-e5-small", "E5")
        )
        row(
            y,
            [
                r["id"],
                name + " " + r["method"],
                {"DONE": "Tam", "PARTIAL": "Kısmi", "BLOCKED": "Bekliyor"}[r["status"]],
                r["units"],
                "—" if r["coverage"] is None else f"{r['coverage']:.1%}",
                "—" if r["gpu_seconds"] is None else f"{r['gpu_seconds']:.2f}",
                "—" if r["cu"] is None else f"{r['cu']:.5f}",
            ],
        )
    for i, t in enumerate(
        [
            "Çıktı birimi metinde cümle grubu, seste kelime, panelde zamanlı olaydır.",
            "Kapsam, bağlantı üretilen kaynak birimlerinin oranıdır. Doğruluğu göstermez.",
            "Ortak model süresi bir kez sayılır. Çizgi, ölçülmeyen veya paylaşılan değerdir.",
            "Doğru, yanlış, zamanlama hatası ve ortak başarı için insan referansı yok.",
            "D doğrudan, T Türkçe üzerinden, U iki yolun uyuşmasıdır.",
        ]
    ):
        line(134 - i * 19, t, size=9)
    page.save()
    return buf.getvalue()


def publish(store, commit, write):
    c = directive(commit)
    gen, reserved, seconds, history = balance(store)
    audit = []
    jobs, attempts = recover(store, audit)
    rows, evidence = evaluate(jobs)
    rt = Runtime(colab())
    available = min(rt.cu(), c["cu_limit_total"] - reserved)
    if (
        datetime.now(UTC) >= datetime.fromisoformat(c["expires_at_utc"])
        or seconds >= c["runtime_seconds_total"]
    ):
        available = 0
    state = {
        "commit": commit,
        "checked": current(),
        "approved": c["cu_limit_total"],
        "available": max(0, available),
        "observed": sum(x["observed_delta"] for x in history),
        "reserved": reserved,
        "seconds": seconds,
        "limit": c["runtime_seconds_total"],
        "expiry": c["expires_at_utc"],
        "closed": len(history),
        "open": len(rt.listing()),
        "attempts": attempts,
        "next_trigger": None,
        "scope": "independent",
        "corpus_done": 0,
    }
    for key in ("DONE", "PARTIAL", "BLOCKED"):
        state[key.lower()] = sum(r["status"] == key for r in rows.values())
    if not write:
        return state
    sources = inspect(store, control=c)
    specs = request()["models"]
    rates = {x["peak_rate"] for x in history if x["peak_rate"]}
    for key, row in rows.items():
        if key == "A06":
            row["gpu_seconds"] = (
                sum(
                    j["inference_s"]
                    for k, j in jobs.items()
                    if k.startswith("C") and j.get("status") == "DONE"
                )
                or None
            )
        if row["gpu_seconds"] and len(rates) == 1:
            row["cu"] = row["gpu_seconds"] * next(iter(rates)) / 3600
    models = {
        k: dict(
            {a: b for a, b in j.items() if a not in ("tracks", "vectors", "ctc")},
            model=specs[k]["model"],
        )
        for k, j in jobs.items()
    }
    errors = [dict(id=k, **v) for k, v in models.items() if v["status"] != "DONE"]
    incidents = []
    for i, h in enumerate(history, 1):
        saved = next((a for a in audit if a["generation"] == i), {})
        if not saved.get("complete"):
            incidents.append(
                {"generation": i, "stage": "session", "error": "INCOMPLETE_CHECKPOINT"}
            )
        incidents.extend(dict(x, generation=i) for x in saved.get("failures", []))
    for k, v in sources.items():
        if v["http"] != 200 or v.get("status"):
            incidents.append(
                {
                    "id": k,
                    "stage": "drive",
                    "http": v["http"],
                    "reason": v.get("status"),
                }
            )
    metrics = {
        "history": audit,
        "billing": [{k: v for k, v in h.items() if k != "owner"} for h in history],
        "vram_note": "torch.cuda.max_memory_allocated excludes CTranslate2 native allocations",
        "experiments": rows,
        "models": models,
        "cu_basis": "estimated shared inference cost once per model",
        "reference": None,
        "comparison": {
            k: compare(g) for k, g in evidence.items() if k.startswith("T") and g
        },
        "evidence": evidence,
    }
    blockers = {
        "drive": sources,
        "rights": "UNKNOWN",
        "inventory": store.inventory,
        "reference": "UNMEASURED",
        "scheduler": "UNAVAILABLE",
        "device": "UNVERIFIED",
        "models": errors,
    }
    version = f"research-{gen - 1:03}-" + digest(state)[:12]
    store.subdir("01", "report", version)
    files = {
        "deneyler.csv": table(rows.values(), list(rows["T01"])),
        "ilerleme.json": encoded(state),
        "metrics.json": encoded(metrics),
        "hatalar.csv": table(
            incidents, ["generation", "id", "stage", "error", "reason", "http", "line"]
        ),
        "engeller.json": encoded(blockers),
        "SON_DURUM.pdf": pdf(state, rows, sources),
    }
    for name, b in files.items():
        fid = store.write("report", name, b)
    store.write(
        "01",
        version + ".json",
        encoded({"version": version, "files": list(files), "state": state}),
    )
    return dict(state, pdf=fid, folder=store.dirs["report"])


def passage_report(store, key, data, rows, jobs, closed_run):
    """Versioned private comparison with reverse links projected onto the Turkish axis."""
    from baslat import require

    require(closed_run["confirmed"], "open")
    store.subdir("02", "passage", "passage-" + key)
    sides = data["sides"]
    by_tr = {}
    for name, row in rows.items():
        method, src, dst = name.split("-")
        for g in row["groups"]:
            a, b = g["source"], g["target"]
            if src != "tr":
                a, b = b, a
            for index in a:
                by_tr.setdefault(index, {}).setdefault(
                    method + ("-forward" if src == "tr" else "-reverse"), {}
                )[dst if src == "tr" else src] = b

    def describe(lang, indices):
        return " | ".join(
            u["text"] + " " + json.dumps(u["parts"], ensure_ascii=False)
            for u in [sides[lang]["units"][i] for i in indices]
        )

    n = len(sides["tr"]["units"])
    samples = []
    for i, options in sorted(by_tr.items()):
        disagree = len({json.dumps(o, sort_keys=True) for o in options.values()}) > 1
        if disagree or i in (0, n // 2, n - 1):
            for variant, links in options.items():
                samples.append(
                    {
                        "index": i,
                        "variant": variant,
                        "diff": disagree,
                        "tr": describe("tr", [i]),
                        "en": describe("en", links.get("en", [])),
                        "de": describe("de", links.get("de", [])),
                    }
                )
    for lang, side in sides.items():
        for note in side["notes"]:
            samples.append(
                {"variant": "note", lang: note["text"] + json.dumps(note["parts"])}
            )
    summary = [
        dict(row, experiment=k, shared_run=key, shared_cu=closed_run["charge"])
        for k, row in rows.items()
    ]
    files = {
        "metrics.json": encoded(
            {
                "jobs": jobs,
                "rows": rows,
                "shared_charge": closed_run["charge"],
                "source_locations": {
                    lang: [u["parts"] for u in side["units"]]
                    for lang, side in sides.items()
                },
                "seconds": closed_run["seconds"],
            }
        ),
        "review.csv": table(samples, ["index", "variant", "diff", "tr", "en", "de"]),
        "directions.csv": table(
            summary,
            [
                "experiment",
                "total",
                "matched",
                "blank",
                "low",
                "coverage",
                "seconds",
                "accuracy",
                "ai_agreement",
                "shared_run",
                "shared_cu",
            ],
        ),
    }
    ids = {}
    for name, payload in list(files.items()):
        if name == "review.csv" and len(payload) > 1024**2:
            del files[name]
            for i in range(0, len(samples), 50):
                files[f"review-{i // 50:03}.csv"] = table(
                    samples[i : i + 50], ["index", "variant", "diff", "tr", "en", "de"]
                )
    for name, payload in files.items():
        ids[name] = store.write("passage", name, payload)
        require(store.read("passage", name) == payload, "readback")
    return ids
