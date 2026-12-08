from pathlib import Path

import numpy as np
import pytest

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats import media as M
from bodhan_mcp.lang import languages as L
from helpers import tone_with_pauses


def test_short_audio_is_one_window() -> None:
    assert M.speech_windows(tone_with_pauses(12.0), 16_000) == [(0.0, 12.0)]


def test_windows_cover_audio_and_respect_limit() -> None:
    rate = 16_000
    samples = tone_with_pauses(185.0, rate)  # a 3-minute voice note
    windows = M.speech_windows(samples, rate, max_s=28.0)
    assert windows[0][0] == 0.0 and windows[-1][1] == pytest.approx(185.0, abs=0.01)
    assert all(end - start <= 28.0 + 1e-6 for start, end in windows)
    assert all(a[1] == b[0] for a, b in zip(windows, windows[1:], strict=False))  # contiguous
    assert 7 <= len(windows) <= 9
    # every cut lands in a pause (silence), not mid-tone
    for _, end in windows[:-1]:
        idx = int(end * rate)
        assert np.abs(samples[max(0, idx - 80): idx + 80]).max() < 100


def test_concat_adds_gaps(tmp_path: Path) -> None:
    a = M.wav_bytes(np.zeros(24_000, dtype="<i2"), 24_000)
    joined = M.concat_wavs([a, a, a], gap_s=0.2)
    assert M.wav_duration(joined) == pytest.approx(3.4, abs=0.01)


def test_to_wav_converts_rate_and_channels(tmp_path: Path) -> None:
    stereo = np.stack([tone_with_pauses(3.0, 44_100)] * 2, axis=1)
    src = tmp_path / "in.wav"
    import wave

    with wave.open(str(src), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44_100)
        w.writeframes(stereo.astype("<i2").tobytes())
    out = M.to_wav(src, tmp_path / "out.wav")
    samples, rate = M.read_wav(out)
    assert rate == 16_000 and M.wav_duration(out) == pytest.approx(3.0, abs=0.05)
    assert M.probe_av(src).duration_s == pytest.approx(3.0, abs=0.05)


def test_pdf_render_and_count(tmp_path: Path) -> None:
    from PIL import Image

    pages = [Image.new("RGB", (400, 500), c) for c in ("white", "gray")]
    pdf = tmp_path / "doc.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:])
    assert M.pdf_page_count(pdf) == 2
    png = M.render_pdf_page(pdf, 1, dpi=72)
    assert png.startswith(b"\x89PNG")
    assert M.kind_of(pdf) == "pdf"


def test_language_codes_normalise() -> None:
    assert L.normalise_code("hi-IN") == "hi"
    assert L.normalise_code("Tamil") == "ta"
    assert L.normalise_code("ks-deva") == "ks-Deva"
    assert L.normalise_code("Odia") == "or"
    with pytest.raises(ToolError) as err:
        L.normalise_code("French")
    assert err.value.code == "unsupported_language"


def test_capability_support_differs_per_model() -> None:
    assert L.require("bho", "transcribe") == "bho"
    with pytest.raises(ToolError) as err:
        L.require("bho", "translate")
    assert err.value.code == "unsupported_capability"
    assert "transcribe" in err.value.hint
    assert L.require("ks-Deva", "speak") == "ks"
    assert L.support("ta")["speak"]["supported"] is True


def test_pick_voice() -> None:
    assert L.pick_voice("bn", gender="female") == "Ishita"
    assert L.pick_voice("ta", gender="male") == "Arun"
    assert L.pick_voice("hi", voice="suhani") == "Suhani"
    with pytest.raises(ToolError):
        L.pick_voice("hi", voice="Morgan")
