"""Free helper tools: inspect a file, check language support, read and write text, list voices."""
from __future__ import annotations

from pathlib import Path

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import read_office
from bodhan_mcp.formats.media import image_size, kind_of, pdf_page_count, probe_av, unsupported_hint
from bodhan_mcp.lang import languages as L
from bodhan_mcp.lang.script import guess_language
from bodhan_mcp.schemas import (
    InspectMediaInput,
    LanguageInput,
    LanguageSupport,
    ListVoicesInput,
    MediaInfo,
    ReadTextInput,
    TextChunk,
    VoiceList,
    WriteTextInput,
    WrittenFile,
)
from bodhan_mcp.text import preview
from bodhan_mcp.tools.context import ToolContext
from bodhan_mcp.workspace import safe_stem


def read_text(path: Path) -> str:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def inspect_media(ctx: ToolContext, inp: InspectMediaInput) -> MediaInfo:
    p = ctx.workspace.resolve_input(inp.path)
    if p.stat().st_size == 0:
        raise ToolError("unsupported_media", f"{p.name} is empty (0 bytes).",
                        "The file may not have finished copying or downloading; send it again.")
    hint = unsupported_hint(p)
    if hint:
        raise ToolError("unsupported_media", f"{p.name}: {hint}", hint)
    kind = kind_of(p)
    info = MediaInfo(path=str(p), kind=kind, format=p.suffix.lower().lstrip(".") or "unknown",
                     size_bytes=p.stat().st_size)
    if kind in ("audio", "video"):
        av = probe_av(p)
        info.duration_s, info.has_audio = av.duration_s, av.has_audio
    elif kind == "pdf":
        info.pages = pdf_page_count(p)
    elif kind == "image":
        size = image_size(p)
        if size:
            info.width, info.height = size
    elif kind == "document":
        doc = read_office(p)
        text = doc.text
        info.pages = len(doc.sections) if doc.kind == "pptx" else None
        info.pictures = len(doc.pictures)
        info.chars = len(text)
        info.untrusted_preview = preview(text, ctx.limits.preview_chars)[0]
        g = guess_language(text)
        info.script, info.language_guess = g.script, g.best
    elif kind == "text":
        text = read_text(p)
        info.chars = len(text)
        info.untrusted_preview = preview(text, ctx.limits.preview_chars)[0]
        g = guess_language(text)
        info.script, info.language_guess = g.script, g.best
    return info


def check_language_support(ctx: ToolContext, inp: LanguageInput) -> LanguageSupport:
    try:
        code = L.normalise_code(inp.language)
    except ToolError as err:
        if err.code != "unsupported_language":
            raise
        return LanguageSupport(
            requested=inp.language, code=err.details.get("code_guess"), name=None,
            supported_anywhere=False, transcribe=False, translate=False, speak=False, ocr=False,
            notes=[err.message, "No Bodhan model can produce output in this language; say so "
                   "instead of producing a substitute."])
    sup = L.support(code)
    notes = [s["reason"] for s in sup.values() if s["reason"] and not s["supported"]]
    if L.SCRIPT.get(code) == "Devanagari" and code != "hi":
        notes.append("Shares the Devanagari script with Hindi; text detection cannot tell them apart.")
    return LanguageSupport(
        requested=inp.language, code=code, name=L.NAMES.get(code), supported_anywhere=True,
        transcribe=bool(sup["transcribe"]["supported"]), translate=bool(sup["translate"]["supported"]),
        speak=bool(sup["speak"]["supported"]), ocr=True, notes=notes)


def read_text_file(ctx: ToolContext, inp: ReadTextInput) -> TextChunk:
    p = ctx.workspace.resolve_input(inp.path)
    if kind_of(p) != "text":
        raise ToolError("unsupported_media", f"{p.name} is not a text file.",
                        "Use ocr_document for images, PDFs and Word/PowerPoint files, transcribe_audio "
                        "for audio and video.")
    text = read_text(p)
    end = min(len(text), inp.offset + inp.limit)
    return TextChunk(path=str(p), offset=inp.offset, next_offset=end if end < len(text) else None,
                     total_chars=len(text), untrusted_text=text[inp.offset:end])


ALLOWED_SUFFIXES = {".md", ".txt", ".json", ".srt", ".csv"}


def write_text_file(ctx: ToolContext, inp: WriteTextInput) -> WrittenFile:
    name = Path(inp.filename).name
    suffix = Path(name).suffix.lower() or ".md"
    if suffix not in ALLOWED_SUFFIXES:
        raise ToolError("invalid_input", f"Cannot write {suffix} files.",
                        "Use one of: " + ", ".join(sorted(ALLOWED_SUFFIXES)))
    if not inp.content.strip():
        raise ToolError("invalid_input", "Refusing to write an empty file.", "Pass the text to save.")
    path = ctx.workspace.new_path(safe_stem(Path(name).stem), suffix)
    path.write_text(inp.content, encoding="utf-8")
    g = guess_language(inp.content)
    ctx.workspace.register(path, kind="text", origin="derived", tool="write_text_file",
                           language=g.best or "")
    return WrittenFile(path=str(path), chars=len(inp.content))


def list_voices(ctx: ToolContext, inp: ListVoicesInput) -> VoiceList:
    if inp.language:
        code = L.require(inp.language, "speak")
        return VoiceList(voices={code: L.VOICES[code]}, styles=list(L.STYLES))
    return VoiceList(voices=L.VOICES, styles=list(L.STYLES))
