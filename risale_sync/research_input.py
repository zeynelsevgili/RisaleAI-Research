"""Independent research examples. Local speech synthesis, no recorded voices."""

import ctypes as C
import subprocess
from pathlib import Path

from baslat import require

TEXT = {
    "tr": [
        "Çocuklar sabah erkenden kütüphaneye gittiler.",
        "Masada üç kitap ve küçük bir defter vardı.",
        "Öğleden sonra yağmur başladı.",
        "Akşam eve dönerken gökyüzünde bir gökkuşağı gördüler.",
    ],
    "en": [
        "The children went to the library early in the morning.",
        "There were three books and a small notebook on the table.",
        "It started to rain in the afternoon.",
        "On their way home in the evening they saw a rainbow in the sky.",
    ],
    "de": [
        "Die Kinder gingen am frühen Morgen in die Bibliothek.",
        "Auf dem Tisch lagen drei Bücher und ein kleines Heft.",
        "Am Nachmittag fing es an zu regnen.",
        "Auf dem Heimweg sahen sie am Abend einen Regenbogen am Himmel.",
    ],
}


def speech():
    import espeakng_loader as loader

    lib = C.CDLL(str(loader.get_library_path()))
    chunks = []

    @C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)
    def callback(samples, n, events):
        if samples and n:
            chunks.append(C.string_at(samples, 2 * n))
        return 0

    rate = lib.espeak_Initialize(
        2, 0, str(Path(loader.get_data_path()).parent).encode(), 0
    )
    require(rate > 0, "speech initialization")
    lib.espeak_SetSynthCallback(callback)
    out = {}
    for lang, lines in TEXT.items():
        chunks.clear()
        require(lib.espeak_SetVoiceByName(lang.encode()) == 0, "voice")
        text = " ".join(lines).encode()
        require(
            lib.espeak_Synth(text, len(text) + 1, 0, 1, 0, 1, None, None) == 0, "speech"
        )
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(rate),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            input=b"".join(chunks),
            capture_output=True,
            check=True,
        ).stdout
        require(32000 < len(raw) < 32000 * 60, "invalid duration")
        out[lang] = raw
    return out
