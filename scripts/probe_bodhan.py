"""Small live checks and experiments on the Bodhan behaviour the agent depends on.

smoke: one call to each of the four models through the agent's own client (about Rs 0.05). Run it
    first on a new machine or key: it shows which key or route fails before a whole task does.

numbers: how Indic-Speak reads digits. Indic-Translate makes one sentence per language; each is
    spoken twice, once with ASCII digits (14) and once with the script's own digits (௧௪), and
    played back to Indic-Transcribe. Live runs showed ASCII digits read as English words in Tamil,
    Malayalam and Hindi, and Kannada digits read in Kannada; this measures every language.

noise: whether padding stops Indic-Transcribe's noise failure. Give a WAV that came back as noise
    (e.g. eval_runs/<run>/.work/*_audio.wav); it is transcribed as is, with silence around it, and
    in halves, each with the cache off.

    python scripts/probe_bodhan.py smoke
    python scripts/probe_bodhan.py numbers [--languages ta ml hi]
    python scripts/probe_bodhan.py noise path/to/audio.wav --language hi
"""
from __future__ import annotations

import argparse
import io
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from bodhan_mcp.api.cache import DiskCache  # noqa: E402
from bodhan_mcp.api.client import BodhanClient  # noqa: E402
from bodhan_mcp.config import Settings  # noqa: E402
from bodhan_mcp.formats.media import pad_wav, read_wav, slice_wav, speech_windows, wav_duration  # noqa: E402
from bodhan_mcp.lang import languages as L  # noqa: E402
from bodhan_mcp.lang import numbers  # noqa: E402
from bodhan_mcp.speech_text import split_noise  # noqa: E402

SENTENCE = "The ration shop number 14 opens on 5 January at 7:15 in the morning."
ZERO = {"Devanagari": 0x0966, "Bengali": 0x09E6, "Gurmukhi": 0x0A66, "Gujarati": 0x0AE6, "Oriya": 0x0B66,
        "Tamil": 0x0BE6, "Telugu": 0x0C66, "Kannada": 0x0CE6, "Malayalam": 0x0D66}


def native_digits(text: str, script: str) -> str:
    zero = ZERO.get(script)
    return text if zero is None else "".join(chr(zero + int(c)) if c.isascii() and c.isdigit() else c for c in text)


def heard_numbers(text: str) -> str:
    english = [d for _s, _e, d, _end in numbers.find(text)]
    digits = "".join(c for c in text if unicodedata.category(c) == "Nd")
    return f"English words -> {english}" if english else (f"digits {digits}" if digits else "own words (or none)")


def probe_numbers(client: BodhanClient, languages: list[str]) -> None:
    for lang in languages:
        script = L.SCRIPT.get(lang, "Latin")
        text = client.translate(SENTENCE, lang).data["content"].strip()
        voice = L.pick_voice(lang, None, None)
        print(f"\n== {L.NAMES.get(lang, lang)} ({lang}), voice {voice}\n   text: {text}")
        for label, variant in (("ASCII digits", text), ("own digits", native_digits(text, script))):
            if label == "own digits" and variant == text:
                print("   own digits: (no separate digits in this script)")
                continue
            wav = client.speak(variant, voice, lang, None).data
            heard = client.transcribe(wav, lang, wav_duration(wav)).data["text"]
            print(f"   {label:12}: heard {heard!r}\n   {'':12}  numbers: {heard_numbers(heard)}")


def smoke(client: BodhanClient) -> None:
    text = client.translate("The library opens at nine.", "ta").data["content"].strip()
    print(f"Indic-Translate   ok  {text!r}")
    wav = client.speak(text, L.pick_voice("ta", None, None), "ta", None).data
    print(f"Indic-Speak       ok  {wav_duration(wav):.1f} s of audio")
    heard = client.transcribe(wav, "ta", wav_duration(wav)).data["text"]
    print(f"Indic-Transcribe  ok  {heard!r}")
    img = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(img).text((30, 80), "Library hours: 9 am to 5 pm", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page = client.ocr(buf.getvalue(), "image/png").data
    print(f"Indic-OCR         ok  {str(page.get('content') or page)[:80]!r}")


def probe_noise(client: BodhanClient, wav_path: Path, lang: str) -> None:
    data = wav_path.read_bytes()
    samples, rate = read_wav(data)
    seconds = len(samples) / rate
    tries = {"as is": data, "padded 0.4 s + 0.3 s": pad_wav(samples, rate)}
    for i, (a, b) in enumerate(speech_windows(samples, rate, max_s=seconds * 0.6, search_s=seconds * 0.3), 1):
        part = slice_wav(samples, rate, a, b)
        tries[f"part {i} ({a:.1f}-{b:.1f} s)"] = part
        tries[f"part {i}, padded"] = pad_wav(read_wav(part)[0], rate)
    for label, wav in tries.items():
        text, noise = split_noise(client.transcribe(wav, lang, wav_duration(wav)).data["text"])
        print(f"{label:28} noise {noise:4}  {text[:90]!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("smoke")
    n = sub.add_parser("numbers")
    n.add_argument("--languages", nargs="+", default=["ta", "ml", "hi", "te", "kn", "bn", "mr", "gu"])
    z = sub.add_parser("noise")
    z.add_argument("wav", type=Path)
    z.add_argument("--language", default="hi")
    args = ap.parse_args()
    settings = Settings.from_env()
    # noise: the same bytes must reach the model again, so no cache
    client = BodhanClient(settings, DiskCache(settings.cache_dir, enabled=args.what != "noise"))
    try:
        if args.what == "smoke":
            smoke(client)
        elif args.what == "numbers":
            probe_numbers(client, args.languages)
        else:
            probe_noise(client, args.wav, args.language)
    finally:
        print(f"\nCost: Rs {client.ledger.total:.3f}")
        client.close()


if __name__ == "__main__":
    main()
