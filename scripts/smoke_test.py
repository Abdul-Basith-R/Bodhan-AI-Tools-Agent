"""Bodhan smoke test v2: real calls to all four models on the routes that work live.

Run from the repo root (Windows PowerShell or any shell):
    pip install requests==2.32.3 python-dotenv==1.0.1 pillow==11.3.0
    python scripts/smoke_test.py
    python scripts/smoke_test.py --image path\\to\\page.png     # OCR a real photo or scan too

Findings so far: POST /translate returns 404 live; POST /v1/chat/completions with a top-level
"target_language" works. Raw responses are saved to smoke_out/. Expected spend: about Rs 0.30.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import unicodedata
import wave
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE = "https://api.bodhan.ai"
OUT = Path("smoke_out")
SOURCE_EN = "The school library opens at nine. Students may borrow three books for two weeks."
VOICES = {"ta": "Anitha", "hi": "Kavya", "bn": "Ishita"}
TABLE_MD = (
    "## Worksheet 3\n\n"
    "| Fraction | Simplest form |\n| --- | --- |\n| 4/8 | 1/2 |\n| 6/9 | 2/3 |\n\n"
    "The area of a circle is $A = \\pi r^2$ where r = 7 cm."
)
LONG_SENTENCES = [
    "Plants make their own food through a process called photosynthesis.",
    "They take in carbon dioxide from the air through tiny pores in their leaves.",
    "Water travels from the roots to the leaves through narrow tubes in the stem.",
    "Chlorophyll, the green pigment in leaves, absorbs energy from sunlight.",
    "Using this energy, the plant combines water and carbon dioxide to make glucose.",
    "Oxygen is released into the air as a by-product of this reaction.",
    "Some of the glucose is used immediately to give the plant energy to grow.",
    "The rest is stored as starch in the roots, stems, seeds and fruits.",
    "Animals, including humans, depend on this stored energy when they eat plants.",
    "Without photosynthesis, there would be almost no oxygen for us to breathe.",
]


def key(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(f"Missing {name}. Put it in .env")
    return value


def post(route: str, key_name: str, label: str, **kwargs) -> requests.Response:
    started = time.time()
    resp = requests.post(f"{BASE}{route}", headers={"Authorization": f"Bearer {key(key_name)}"},
                         timeout=120, **kwargs)
    ms = int((time.time() - started) * 1000)
    rate = {k: v for k, v in resp.headers.items() if "ratelimit" in k.lower() or k.lower() == "x-request-id"}
    print(f"\n=== {label}: HTTP {resp.status_code} in {ms} ms  {rate}")
    return resp


def as_json(resp: requests.Response) -> object:
    try:
        return resp.json()
    except ValueError:
        return {"non_json_body": resp.text[:500], "content_type": resp.headers.get("content-type")}


def save(name: str, payload: object) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def cer(reference: str, hypothesis: str) -> float:
    def norm(s: str) -> str:
        s = unicodedata.normalize("NFC", s)
        return "".join(c for c in s if not c.isspace() and unicodedata.category(c)[0] != "P")

    ref, hyp = norm(reference), norm(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def translate(text: str, target: str, label: str, fname: str, script: str | None = None) -> str:
    body = {"model": "indic-translate", "target_language": target,
            "messages": [{"role": "user", "content": text}]}
    if script:
        body["script"] = script
    resp = post("/v1/chat/completions", "BODHAN_TRANSLATE_KEY", label, json=body)
    data = as_json(resp)
    save(fname, data)
    if resp.status_code != 200 or not isinstance(data, dict) or "choices" not in data:
        print(json.dumps(data, ensure_ascii=False, indent=2)[:800])
        return ""
    choice = data["choices"][0]
    extra = {k: v for k, v in data.items() if k not in {"id", "created", "model", "object",
                                                         "system_fingerprint", "choices", "usage"}}
    print(f"finish_reason={choice.get('finish_reason')} usage={data.get('usage')} extra_top_level={extra}")
    content = choice["message"]["content"]
    print(content[:1500])
    return content


def probe_translation() -> dict[str, str]:
    out = {lang: translate(SOURCE_EN, lang, f"translate en->{lang}", f"translate_{lang}.json")
           for lang in VOICES}
    translate(SOURCE_EN, "fr", "translate en->fr (expect an error envelope)", "translate_fr.json")
    translate(SOURCE_EN, "hi", "translate en->hi script=roman", "translate_hi_roman.json", script="roman")
    translate(TABLE_MD, "hi", "translate Markdown table + LaTeX -> hi (are pipes and $...$ kept?)",
              "translate_table_hi.json")
    long_text = " ".join(LONG_SENTENCES * 7)
    print(f"\n(long input: {len(long_text)} characters)")
    long_out = translate(long_text, "ta", "translate long text -> ta (truncation and latency)",
                         "translate_long_ta.json")
    if long_out:
        print(f"long output length: {len(long_out)} characters")
    return out


def speak(text: str, lang: str) -> bytes:
    resp = post("/v1/audio/speech", "BODHAN_SPEAK_KEY", f"speak {lang} ({VOICES[lang]})", json={
        "model": "indic-speak", "input": text, "voice": VOICES[lang],
        "instructions": json.dumps({"lang": lang})})
    if resp.status_code != 200:
        save(f"speak_{lang}_error.json", as_json(resp))
        print(json.dumps(as_json(resp), ensure_ascii=False)[:600])
        return b""
    OUT.mkdir(exist_ok=True)
    (OUT / f"speak_{lang}.wav").write_bytes(resp.content)
    with wave.open(io.BytesIO(resp.content)) as w:
        secs = w.getnframes() / w.getframerate()
        print(f"content-type={resp.headers.get('content-type')} {w.getframerate()} Hz, "
              f"{w.getnchannels()} ch, {w.getsampwidth() * 8} bit, {secs:.2f} s for {len(text)} chars "
              f"= {len(text) / max(secs, 0.01):.1f} chars/s")
    return resp.content


def transcribe(audio: bytes, lang: str | None, expected: str) -> None:
    data = {"model": "indic-transcribe", **({"language": lang} if lang else {})}
    label = f"transcribe {'language=' + lang if lang else 'auto-detect'}"
    resp = post("/v1/audio/transcriptions", "BODHAN_TRANSCRIBE_KEY", label, data=data,
                files={"file": ("clip.wav", audio, "audio/wav")})
    body = as_json(resp)
    save(f"transcribe_{lang or 'auto'}.json", body)
    print(json.dumps(body, ensure_ascii=False)[:600])
    if isinstance(body, dict) and body.get("text"):
        print(f"round-trip CER vs translation: {cer(expected, body['text']):.3f}")


def bad_voice() -> None:
    resp = post("/v1/audio/speech", "BODHAN_SPEAK_KEY", "speak with bad voice (expect 422)", json={
        "model": "indic-speak", "input": "test", "voice": "NoSuchVoice",
        "instructions": json.dumps({"lang": "ta"})})
    save("speak_bad_voice.json", as_json(resp))
    print(json.dumps(as_json(resp), ensure_ascii=False)[:800])


def make_test_page() -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1240, 900), "white")
    d = ImageDraw.Draw(img)
    try:
        font, big = ImageFont.truetype("arial.ttf", 34), ImageFont.truetype("arialbd.ttf", 46)
    except OSError:
        font, big = ImageFont.load_default(size=34), ImageFont.load_default(size=46)
    d.text((80, 60), "Worksheet 3: Fractions", font=big, fill="black")
    d.text((80, 150), "Write each fraction in its simplest form.", font=font, fill="black")
    rows = [("Fraction", "Simplest form"), ("4/8", "1/2"), ("6/9", "2/3"), ("10/25", "2/5")]
    for i, (a, b) in enumerate(rows):
        y = 240 + i * 80
        d.rectangle([80, y, 600, y + 80], outline="black", width=2)
        d.rectangle([600, y, 1120, y + 80], outline="black", width=2)
        d.text((100, y + 22), a, font=font, fill="black")
        d.text((620, y + 22), b, font=font, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    OUT.mkdir(exist_ok=True)
    (OUT / "ocr_test_page.png").write_bytes(buf.getvalue())
    return buf.getvalue()


def ocr(image_path: str | None) -> None:
    raw = Path(image_path).read_bytes() if image_path else make_test_page()
    mime = "image/jpeg" if image_path and image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    uri = f"data:{mime};base64,{base64.b64encode(raw).decode()}"
    resp = post("/v1/chat/completions", "BODHAN_OCR_KEY", f"ocr {image_path or 'generated page'}", json={
        "model": "indic-ocr", "table_format": "markdown",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]})
    body = as_json(resp)
    save("ocr.json" if not image_path else "ocr_image.json", body)
    if resp.status_code != 200 or not isinstance(body, dict) or "choices" not in body:
        print(json.dumps(body, ensure_ascii=False)[:800])
        return
    print("--- page markdown ---")
    print(body["choices"][0]["message"]["content"][:1500])
    print("--- blocks ---")
    for b in body.get("blocks", []):
        print(f"{b.get('order')}: {b.get('label')}/{b.get('type')} conf={b.get('conf')} "
              f"bbox={b.get('bbox_xyxy')} text={str(b.get('text'))[:50]!r}")
    print(f"usage={body.get('usage')}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="also OCR this PNG or JPEG")
    args = ap.parse_args()
    load_dotenv()

    translations = probe_translation()
    for lang, text in translations.items():
        if not text:
            continue
        audio = speak(text, lang)
        if audio:
            transcribe(audio, lang, text)
            if lang == "ta":
                transcribe(audio, None, text)
    bad_voice()
    ocr(None)
    if args.image:
        ocr(args.image)
    print(f"\nDone. Raw responses in {OUT.resolve()}. Paste this whole console output back.")


if __name__ == "__main__":
    main()
