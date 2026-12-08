"""detect_language: the language of a file whose language is not stated.

Text: by script, free. Audio/video: the first window is transcribed with auto-detect and the
transcript's script decides (Indic-Transcribe returns text only, no language field). Image/PDF: the
first page is OCR'd with the exact bytes ocr_document would send, so a later OCR is a cache hit.
"""
from __future__ import annotations

from pathlib import Path

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import read_office
from bodhan_mcp.formats.media import kind_of
from bodhan_mcp.lang.script import guess_language
from bodhan_mcp.schemas import DetectLanguageInput, LanguageDetection
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.tools.files import read_text
from bodhan_mcp.tools.ocr import blocks_to_markdown, page_image, read_office_document
from bodhan_mcp.tools.speech import audio_windows, transcribe_windows


def detect_language(ctx: ToolContext, inp: DetectLanguageInput) -> LanguageDetection:
    p = ctx.workspace.resolve_input(inp.path)
    kind = kind_of(p)
    if kind == "text":
        text, method = read_text(p), "script"
    elif kind in ("audio", "video"):
        windows, _ = audio_windows(ctx, p)
        text, method = transcribe_windows(ctx, windows[:1], None)[0], "transcription"
    elif kind == "document":
        text, method = read_office(p).text, "script"
        if not text.strip():  # only pictures: read them
            text, method = read_text(Path(read_office_document(ctx, p, None).markdown_path)), "ocr"
    elif kind in ("image", "pdf"):
        data, mime = page_image(p, 0, ctx.limits.ocr_dpi, ctx.limits.ocr_max_side_px)
        res = ctx.ocr(data, mime)
        text, method = blocks_to_markdown(res["content"], res["blocks"])[0], "ocr"
    else:
        raise ToolError("unsupported_media", f"Cannot detect the language of {p.name}.",
                        "Pass text, audio, video, an image or a PDF.")
    g = guess_language(text)
    note = g.note or ("" if g.best else "No speech or text was found.")
    return LanguageDetection(path=str(p), method=method, script=g.script, best=g.best,
                             candidates=g.candidates, ambiguous=g.ambiguous, note=note)
