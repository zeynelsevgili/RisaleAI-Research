import csv
import io
from datetime import datetime
from zoneinfo import ZoneInfo

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from baslat import encoded, require
from suite_catalog import ID, SPLIT, catalog, digest

BLOCKS = {
    "WAIT_INPUT": "İzinli baskı, bölüm ve sürüm özeti, ses için kayıt ve okuyucu eksik.",
    "WAIT_RIGHTS": "Bulut, türev ve gerekirse indirme için doğrulanmış kapsam yok.",
    "WAIT_BUDGET": "Kampanya süresi, CU ve hızlandırıcı yetkisi yok.",
    "WAIT_REVIEW": "Bağımsız referans ve doğrulanmış model lisansı gerekiyor.",
    "WAIT_DEVICE": "Media3 ve cihaz ölçümleri için yetkili fiziksel Android yok.",
    "WAIT_CAPABILITY": "Tekil bulut işçisi ve bağımsız zamanlayıcı doğrulanmadı.",
}


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def rows_for(state):
    rows = []
    for k, spec in catalog().items():
        rows.append(
            {
                "campaign": ID,
                "experiment": k,
                "run": state["run"],
                "data": "independent-fixture-v1",
                "split": SPLIT["id"],
                "reference": "none",
                "commit": state["commit"],
                "model": spec.get("model"),
                "revision": spec.get("revision"),
                "settings": digest(spec),
                "seed": 42,
                "method": spec["method"],
                "languages": "tr/en/de",
                "work": "garden",
                "reader": "fixture" if k[0] != "T" else None,
                "device": "simulation",
                "precision": "fixture",
                "start": state["started"],
                "end": state["finished"],
                "adapter": state["adapters"][k],
                "real": "WAIT_INPUT",
                "reason": spec["reason"],
                "cu": 0,
                "attempts": 1,
            }
        )
    return rows


def pdf(state):
    pdfmetrics.registerFont(
        TTFont("Suite", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    )
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(390, 700), invariant=True)
    c.setTitle("RisaleAI • Senkronizasyon deneyleri")

    def line(y, text, size=11, color="#16324a", x=22):
        require(
            pdfmetrics.stringWidth(text, "Suite", size) <= 378 - x and y >= 12,
            "overflow",
        )
        c.setFont("Suite", size)
        c.setFillColor(color)
        c.drawString(x, y, text)

    def page(number, title):
        c.setFillColorRGB(0.04, 0.16, 0.22)
        c.rect(0, 590, 390, 110, fill=1, stroke=0)
        line(
            666,
            "RİSALEAI     /     SENKRONİZASYON                         0"
            + str(number)
            + "   /   02",
            10,
            "#98e5cd",
        )
        line(624, title, 21, "#ffffff")
        line(20, "ÖZEL    •    " + state["run"] + "    •    " + state["commit"][:8], 9)

    def section(y, title):
        line(y, title, 14, "#007460")

    local = datetime.fromisoformat(state["finished"]).astimezone(
        ZoneInfo("Europe/Istanbul")
    )
    page(1, "Deney durumu")
    line(562, local.strftime("%d.%m.%Y   %H:%M:%S   İstanbul") + "   •   Son hesaplama")
    section(519, "22 / 22 sentetik bağdaştırıcı kontrolü")
    line(492, "Gerçek deneyler    0 izinli    /    0 tamamlandı    /    22 bekliyor")
    for i, (name, n) in enumerate([("Metin", 8), ("Ses", 8), ("Çift ekran", 6)]):
        y = 455 - i * 50
        line(y, f"{name}     {n} kontrol geçti", 12)
        line(y - 18, "   ".join(k for k in state["adapters"] if k[0] == "TAM"[i]), 10)
    section(295, "Bütçe ve devam")
    for i, s in enumerate(
        [
            "0 CU kullanıldı. Kalan yetki 0 CU ve 0 saniye.",
            "Kampanyanın açtığı oturum yok. Kapatma gerekmedi.",
            "Üç çıktı grubu doğrulandı. Gerçek model çalıştırılmadı.",
            "Sonraki iş izinli TR ↔ EN ve TR ↔ DE metin eşleştirmesi.",
            "Otomatik tetikleme yok. Bitiş süresi hesaplanamıyor.",
        ]
    ):
        line(266 - 23 * i, s)
    section(132, "Araştırma kararı")
    line(104, "En iyi yöntem ve en zayıf dil yönü ÖLÇÜLMEDİ.")
    line(81, "Yapay vektör ve zaman kontrolleri kalite kanıtı sağlamaz.")
    line(58, "Kayıt özeti   " + state["seal"][:24], 10)
    c.showPage()
    page(2, "Kanıt ve eksikler")
    for i, (title, a, b) in enumerate(
        [
            (
                "Metin • T01–T08",
                "Zincir ve gruplu eşleme iki yönde bağımsız sınandı.",
                "Anlam isabeti ve külliyat kapsamı ÖLÇÜLMEDİ.",
            ),
            (
                "Ses • A01–A08",
                "Yapay zamanlar, sıralı bağlar, DTW ve CTC yolları sınandı.",
                "İnsan işaretleri, WER, CER ve zaman hatası ÖLÇÜLMEDİ.",
            ),
            (
                "Çift ekran • M01–M06",
                "Doğrudan, Türkçe üzerinden ve uzlaşı yolları sınandı.",
                "Ortak doğruluk ve cihaz gecikmesi ÖLÇÜLMEDİ.",
            ),
        ]
    ):
        y = 554 - i * 90
        section(y, title)
        line(y - 25, a)
        line(y - 45, b)
    section(279, "Devam koşulları")
    for i, text in enumerate(BLOCKS.values()):
        line(252 - 22 * i, text, 10)
    line(96, "Karşılaştırılabilir gerçek koşu ve hata kümesi yok.")
    line(73, "Önceki sürüme göre fark ÖLÇÜLMEDİ. Yayın kapalı.")
    c.save()
    return buf.getvalue()


def artifacts(state, metrics):
    rows = rows_for(state)
    review = {
        "schema": 1,
        "blind": True,
        "fields": [
            "unit_id",
            "edition",
            "allowed_groups",
            "no_match",
            "record_digest",
            "occurrence_id",
            "start_ms",
            "end_ms",
            "reviewer",
            "disagreement",
        ],
        "sampling": ["difficult", "random_high_confidence"],
        "second_review": True,
    }
    return {
        ("01", "SON_DURUM.pdf"): pdf(state),
        ("01", "ilerleme.json"): encoded(state),
        ("01", "deneyler.csv"): table(rows),
        ("01", "engeller.json"): encoded(BLOCKS),
        ("run", "metrics.json"): encoded(metrics),
        ("run", "hatalar.csv"): table(
            [
                {"id": k, "reason": "WAIT_INPUT", "measured": False}
                for k in state["adapters"]
            ]
        ),
        ("run", "comparison.json"): encoded(
            {
                "winner": None,
                "reason": "NO_INDEPENDENT_REFERENCE",
                "results": metrics["adapter_checks"],
            }
        ),
        ("04", "review.json"): encoded(review),
    }
