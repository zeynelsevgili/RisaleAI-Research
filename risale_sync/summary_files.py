"""Private, deterministic summaries from verified fixture checkpoints."""

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO

from baslat import encoded, require
from otonom import sha

AREA = "01_Durum"


def pdf(m):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    pdfmetrics.registerFont(
        TTFont("TR", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    buf = BytesIO()
    c = Canvas(buf, pagesize=(360, 560), invariant=True)
    c.setTitle("RisaleAI • Senkron")
    c.setFillColorRGB(0.04, 0.17, 0.23)
    c.rect(0, 425, 360, 135, fill=1, stroke=0)

    def label(y, text, size=12, color="#173545"):
        c.setFont("TR", size)
        c.setFillColor(color)
        c.drawString(20, y, text)

    label(523, "RİSALEAI     /     SENKRON     •     01", 11, "#99dfcc")
    label(479, "4 / 4 aşama tamamlandı", 23, "#ffffff")
    label(448, "Sentetik kontrol   •   0 CU   •   Yayın kapalı", 11, "#ffffff")
    label(392, "Doğrulanan akış", 16)
    for i, line in enumerate(
        [
            "TR → EN ve TR → DE örnek grupları",
            "UTF-16 sınırları ve sentetik zamanlar",
            "İki ekran arasında örnek konum aktarımı",
            "Kuyruk ve çıktı bütünlüğü",
        ]
    ):
        label(361 - 26 * i, "✓  " + line)
    label(244, "Gerçek işler bekliyor", 16)
    for i, line in enumerate(
        [
            "Yayın ve baskı izinleri doğrulanmadı.",
            "Hızlandırıcı yetkisi ve bütçe yok.",
            "Gerçek metin, ses ve cihaz ölçülmedi.",
            "Sonraki otomatik çağrı planlanmadı.",
        ]
    ):
        label(216 - 22 * i, line, 11)
    label(102, "Kontrol noktası   " + m["checkpoint"][:16], 10)
    label(80, m["completed_utc"] + "   UTC", 10)
    label(44, "Özel deney raporu   /   İnsan onayı bekleniyor", 10, "#146956")
    c.save()
    return buf.getvalue()


def publish(store, cfg, s, digest, elapsed):
    store.experiment(cfg["campaign"])
    raw, _ = store.read("run", "metrics.json")
    if raw is None:
        metrics = dict(
            schema=1,
            checkpoint=digest,
            completed_utc=datetime.fromtimestamp(
                s["heartbeat_unix"], timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S"),
            mode="synthetic_only",
            jobs=s["jobs"],
            directions=["tr-en", "tr-de"],
            cu=0,
            versions={"python": platform.python_version(), "numpy": version("numpy")},
            seconds_to_snapshot=elapsed,
            upload_seconds_this_process=store.upload,
            quality=None,
            human_timing=None,
            device=None,
            ram=None,
            vram=None,
            cu_per_audio_hour=None,
            cu_per_1000_passages=None,
            eta=None,
            blocked={
                "real": "WAIT_RIGHTS",
                "runtime": "WAIT_BUDGET",
                "device": "WAIT_REVIEW",
            },
            release=False,
        )
        raw = encoded(metrics)
        store.save("run", "metrics.json", raw)
    metrics = json.loads(raw)
    require(metrics["checkpoint"] == digest and metrics["jobs"] == s["jobs"], "metrics")
    store.save("run", "settings.json", encoded(cfg))
    csv = "stage,status,attempts,mode,cu\n" + "".join(
        f"{key},DONE,{s['jobs'][key]['attempts']},synthetic,0\n"
        for key in ("text", "audio", "joint", "report")
    )
    files = {"SON_DURUM.pdf": pdf(metrics), "deneyler.csv": csv.encode()}
    files["ilerleme.json"] = encoded(
        dict(
            **metrics,
            done=4,
            total=4,
            status="FIXTURE_COMPLETE",
            next_trigger=None,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    for name, data in files.items():
        store.save(AREA, name, data)
    return store.ids["SON_DURUM.pdf"]
