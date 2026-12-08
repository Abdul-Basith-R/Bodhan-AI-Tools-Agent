"""Audio, video, PDF and image plumbing. No model calls here.

ffmpeg comes from the imageio-ffmpeg wheel (a bundled static binary), so there is no system
dependency on Windows, macOS or Linux; set IMAGEIO_FFMPEG_EXE to use another binary.
Silence-aware audio windows are computed in numpy, so they are unit-testable without ffmpeg.
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import ToolError

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".amr", ".aiff", ".aif"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".3gp"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".heic", ".heif", ".avif"}
PDF_EXT = {".pdf"}
DOCUMENT_EXT = {".docx", ".pptx"}   # read by documents.py: own text directly, pictures via Indic-OCR
TEXT_EXT = {".txt", ".md", ".markdown", ".srt", ".vtt", ".csv", ".tsv", ".json", ".html", ".htm", ".xml"}
PHOTO_EXT = {".jpg", ".jpeg", ".heic", ".heif", ".avif"}  # camera photos: sent to OCR as JPEG, not PNG

# Formats people send that no tool reads, with what to do instead (shown to the user).
UNSUPPORTED_HINTS = {
    ".doc": "Old Word format: save it as .docx or PDF.",
    ".ppt": "Old PowerPoint format: save it as .pptx or PDF.",
    ".xls": "Spreadsheets are not supported: save the sheet as CSV.",
    ".xlsx": "Spreadsheets are not supported: save the sheet as CSV.",
    ".odt": "OpenDocument text is not supported: save it as .docx or PDF.",
    ".rtf": "RTF is not supported: save it as .docx, PDF or plain text.",
    ".pages": "Apple Pages files are not supported: export as PDF or .docx.",
    ".key": "Keynote files are not supported: export as PDF or .pptx.",
    ".epub": "E-books are not supported: export the chapter as PDF or text.",
    ".zip": "Archives are not opened: extract the files and pass them directly.",
    ".rar": "Archives are not opened: extract the files and pass them directly.",
    ".7z": "Archives are not opened: extract the files and pass them directly.",
}


def unsupported_hint(path: Path) -> str | None:
    return UNSUPPORTED_HINTS.get(path.suffix.lower())


def kind_of(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in DOCUMENT_EXT:
        return "document"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in VIDEO_EXT:
        return "video"
    if ext in IMAGE_EXT:
        return "image"
    if ext in PDF_EXT:
        return "pdf"
    if ext in TEXT_EXT:
        return "text"
    head = path.read_bytes()[:16] if path.is_file() else b""
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "audio"
    if head[:8] == b"\x89PNG\r\n\x1a\n" or head[:3] == b"\xff\xd8\xff":
        return "image"
    try:
        path.read_text(encoding="utf-8")
        return "text"
    except (UnicodeDecodeError, OSError):
        return "unknown"


# ---- ffmpeg ---------------------------------------------------------------------------------
def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
    raise ToolError("missing_configuration", "ffmpeg is not available.",
                    "pip install imageio-ffmpeg, or install ffmpeg and put it on PATH.")


def run_ffmpeg(args: list[str], timeout: float = 180.0) -> subprocess.CompletedProcess[bytes]:
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ToolError("timeout", "ffmpeg took too long.", "Try a shorter file.") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        raise ToolError("media_error", f"ffmpeg failed: {tail or 'unknown error'}",
                        "The file may be corrupt or in an unsupported format.")
    return proc


@dataclass
class AVInfo:
    duration_s: float | None
    has_audio: bool
    has_video: bool


def probe_av(path: Path) -> AVInfo:
    """Duration and streams from `ffmpeg -i` (no ffprobe needed)."""
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)],
                          capture_output=True, timeout=60, check=False)
    err = proc.stderr.decode("utf-8", "replace")
    if "Invalid data found" in err or "No such file" in err:
        raise ToolError("unsupported_media", f"Cannot read {path.name} as audio or video.",
                        "Use a common format such as WAV, MP3, M4A or MP4.")
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    return AVInfo(duration, bool(re.search(r"Stream #.*Audio:", err)),
                  bool(re.search(r"Stream #.*Video:", err)) and "Video: png" not in err
                  and "Video: mjpeg" not in err)


def to_wav(src: Path, dst: Path, rate: int = 16_000) -> Path:
    """Any audio or video file to mono PCM16 WAV (the audio track only)."""
    run_ffmpeg(["-i", str(src), "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(dst)])
    if not dst.exists() or dst.stat().st_size <= 44:
        raise ToolError("unsupported_media", f"{src.name} has no audio track.",
                        "Pass a file that contains speech.")
    return dst


def wav_to_mp3(src: Path, dst: Path, comment: str) -> Path:
    run_ffmpeg(["-i", str(src), "-c:a", "libmp3lame", "-q:a", "3", "-metadata", f"comment={comment}",
                "-metadata", "artist=AI-generated (Bodhan Indic-Speak)", str(dst)])
    return dst


# ---- WAV helpers ----------------------------------------------------------------------------
def read_wav(data: bytes | Path) -> tuple[np.ndarray, int]:
    """Mono int16 samples and the sample rate."""
    raw = data.read_bytes() if isinstance(data, Path) else data
    with wave.open(io.BytesIO(raw)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ToolError("unsupported_media", f"Expected 16-bit WAV, got {width * 8}-bit.",
                        "Convert with to_wav first.")
    samples = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype("<i2")
    return samples, rate


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def pad_wav(samples: np.ndarray, rate: int, before_s: float = 0.4, after_s: float = 0.3) -> bytes:
    """Silence around a clip. Speech made by Indic-Speak starts at its first sample."""
    pad = lambda s: np.zeros(int(rate * s), dtype=samples.dtype)  # noqa: E731
    return wav_bytes(np.concatenate([pad(before_s), samples, pad(after_s)]), rate)


def wav_duration(data: bytes | Path) -> float:
    raw = data.read_bytes() if isinstance(data, Path) else data
    with wave.open(io.BytesIO(raw)) as w:
        return w.getnframes() / float(w.getframerate())


def speech_windows(samples: np.ndarray, rate: int, max_s: float = 28.0, search_s: float = 8.0,
                   frame_ms: int = 30) -> list[tuple[float, float]]:
    """Cut points (start, end) in seconds: each window <= max_s, cut at the quietest point found in
    the last `search_s` seconds before the limit, so words are not split. Covers the whole file."""
    total = len(samples) / rate
    if total <= max_s:
        return [(0.0, round(total, 3))]
    hop = max(1, int(rate * frame_ms / 1000))
    n_frames = len(samples) // hop
    frames = samples[: n_frames * hop].astype(np.float32).reshape(n_frames, hop)
    energy = np.sqrt((frames ** 2).mean(axis=1) + 1e-9)
    smooth = np.convolve(energy, np.ones(10) / 10, mode="same")  # ~300 ms window
    windows: list[tuple[float, float]] = []
    start = 0.0
    while total - start > max_s:
        lo = int((start + max_s - search_s) * 1000 / frame_ms)
        hi = int((start + max_s) * 1000 / frame_ms)
        lo = max(lo, int(start * 1000 / frame_ms) + 1)
        segment = smooth[lo:hi]
        cut_frame = lo + int(np.argmin(segment)) if len(segment) else hi
        cut = min(cut_frame * frame_ms / 1000.0, start + max_s)
        if cut <= start:
            cut = start + max_s
        windows.append((round(start, 3), round(cut, 3)))
        start = cut
    windows.append((round(start, 3), round(total, 3)))
    return windows


def resample_wav(data: bytes, rate: int = 16_000) -> bytes:
    """Mono PCM16 WAV at another sample rate (linear interpolation; enough for speech recognition)."""
    samples, src_rate = read_wav(data)
    if src_rate == rate:
        return data
    n = max(1, int(len(samples) * rate / src_rate))
    x = np.linspace(0, len(samples) - 1, n)
    return wav_bytes(np.interp(x, np.arange(len(samples)), samples).astype("<i2"), rate)


def slice_wav(samples: np.ndarray, rate: int, start: float, end: float) -> bytes:
    return wav_bytes(samples[int(start * rate): int(end * rate)], rate)


def is_mostly_silent(samples: np.ndarray, threshold: float = 120.0) -> bool:
    if len(samples) == 0:
        return True
    return float(np.sqrt((samples.astype(np.float32) ** 2).mean())) < threshold


def concat_wavs(chunks: list[bytes], gap_s: float = 0.18) -> bytes:
    """Join WAV chunks (same rate expected; resampled by repetition-free linear interp if not)."""
    if not chunks:
        raise ToolError("internal_error", "No audio chunks to join.", "")
    decoded = [read_wav(c) for c in chunks]
    rate = decoded[0][1]
    gap = np.zeros(int(rate * gap_s), dtype="<i2")
    parts: list[np.ndarray] = []
    for i, (samples, r) in enumerate(decoded):
        if r != rate:
            x = np.linspace(0, len(samples) - 1, int(len(samples) * rate / r))
            samples = np.interp(x, np.arange(len(samples)), samples).astype("<i2")
        if i:
            parts.append(gap)
        parts.append(samples)
    return wav_bytes(np.concatenate(parts), rate)


# ---- documents and images -------------------------------------------------------------------
def pdf_page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise ToolError("unsupported_media", f"Cannot open {path.name} as a PDF.",
                        "The PDF may be encrypted or corrupt.") from exc
    try:
        return len(pdf)
    finally:
        pdf.close()


def render_pdf_page(path: Path, index: int, dpi: int = 200) -> bytes:
    """One PDF page as PNG bytes. The PDF's own text layer is never used."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[index]
        image = page.render(scale=dpi / 72).to_pil()
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    finally:
        pdf.close()


_HEIF_READY = False


def _register_heif() -> None:
    """iPhone photos are HEIC; Pillow reads them once pillow-heif registers its opener."""
    global _HEIF_READY
    if _HEIF_READY:
        return
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    _HEIF_READY = True


def _prepare_image(source: Path | bytes, name: str, max_side: int) -> tuple[bytes, str, tuple[int, int]]:
    from PIL import Image, ImageOps

    _register_heif()
    try:
        with Image.open(source if isinstance(source, Path) else io.BytesIO(source)) as im:
            im.seek(0)
            img = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as exc:
        heic = Path(name).suffix.lower() in (".heic", ".heif")
        raise ToolError("unsupported_media", f"Cannot open {name} as an image.",
                        "Install pillow-heif to read iPhone HEIC photos." if heic else
                        "Use PNG, JPEG, WebP, TIFF or HEIC.") from exc
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    if Path(name).suffix.lower() in PHOTO_EXT:
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), "image/jpeg", img.size
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), "image/png", img.size


def image_for_ocr(path: Path, max_side: int = 3000) -> tuple[bytes, str, tuple[int, int]]:
    """Upright RGB image as PNG (scans, screenshots) or JPEG (camera photos), downscaled if huge.
    Returns (bytes, mime, size)."""
    return _prepare_image(path, path.name, max_side)


def image_bytes_for_ocr(data: bytes, name: str, max_side: int = 3000) -> tuple[bytes, str, tuple[int, int]]:
    """Same as image_for_ocr for a picture held in memory (e.g. one embedded in a .docx)."""
    return _prepare_image(data, name, max_side)


def image_size(path: Path | bytes) -> tuple[int, int] | None:
    from PIL import Image

    _register_heif()
    try:
        with Image.open(path if isinstance(path, Path) else io.BytesIO(path)) as im:
            return im.size
    except Exception:
        return None
