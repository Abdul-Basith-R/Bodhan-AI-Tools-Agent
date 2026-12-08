"""ocr_document: page images or PDFs to clean Markdown with Indic-OCR, page by page.

Word and PowerPoint files are read too: their own text directly (formats/documents.py), and any pictures
inside them with Indic-OCR, so one tool reads every kind of document a person might send."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import Picture, read_office
from bodhan_mcp.formats.media import image_bytes_for_ocr, image_for_ocr, kind_of, pdf_page_count, render_pdf_page
from bodhan_mcp.lang.script import guess_language
from bodhan_mcp.schemas import OcrInput, OcrResult
from bodhan_mcp.text import preview
from bodhan_mcp.tools.context import ToolContext

DROP_LABELS = {"header", "footer", "pageheader", "pagefooter", "page-header", "page-footer",
               "page_number", "page-number", "pagenumber", "page-footnote"}
HEADING_LABELS = {"title": "#", "section-title": "##", "sectiontitle": "##", "section_title": "##",
                  "doctitle": "#"}


def parse_pages(spec: str | None, total: int) -> list[int]:
    """'1-3,5' -> [0, 1, 2, 4] (0-based). None -> all pages."""
    if not spec:
        return list(range(total))
    pages: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ToolError("invalid_input", f"Bad page range '{part}'.", "Use a form like '1-3,5'.")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if a < 1 or b > total or a > b:
            raise ToolError("invalid_input", f"Pages {part} are outside 1-{total}.",
                            f"The document has {total} pages.")
        pages.update(range(a - 1, b))
    return sorted(pages)


def page_image(path: Path, index: int, dpi: int, max_side: int) -> tuple[bytes, str]:
    """The exact bytes sent to OCR for a page, shared with detect_language so the cache is reused."""
    if kind_of(path) == "pdf":
        return render_pdf_page(path, index, dpi), "image/png"
    data, mime, _ = image_for_ocr(path, max_side)
    return data, mime


def blocks_to_markdown(content: str, blocks: list[dict[str, Any]]) -> tuple[str, float | None]:
    """Rebuild a page from labelled blocks: headings marked, running headers and footers dropped.
    Falls back to the model's own Markdown when blocks carry no text."""
    usable = [b for b in blocks if str(b.get("text") or "").strip()]
    confs = [float(b["conf"]) for b in usable if isinstance(b.get("conf"), (int, float))]
    mean_conf = sum(confs) / len(confs) if confs else None
    if not usable:
        return content.strip(), mean_conf
    parts: list[str] = []
    for b in sorted(usable, key=lambda x: x.get("order", 0)):
        label = str(b.get("label") or "").lower().replace(" ", "")
        btype = str(b.get("type") or "").lower().replace(" ", "")
        text = str(b["text"]).strip()
        if label in DROP_LABELS or btype in DROP_LABELS:
            continue
        mark = HEADING_LABELS.get(label) or HEADING_LABELS.get(btype)
        if mark and not text.startswith("#"):
            parts.append(f"{mark} {text}")
        elif label in ("formula", "equation") and not text.startswith("$"):
            parts.append(f"$$\n{text}\n$$")
        elif label in ("table", "list", "list-item", "code") or btype in ("table", "list", "code"):
            parts.append(text)
        else:
            parts.append(unwrap(text))
    return "\n\n".join(parts).strip(), mean_conf


def unwrap(text: str) -> str:
    """Join the line breaks a printed page put inside a paragraph ('lakes and\\nrivers'), and mend
    words hyphenated across lines ('trans-\\nport'). Line breaks that start a list item are kept."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\n(?!\s*([-*+]|\d+[.)])\s)", " ", text).strip()


def join_pages(pages: list[str]) -> str:
    """Join pages, mending a sentence split across a page break."""
    out = ""
    for page in pages:
        if not page:
            continue
        if out and re.search(r"[A-Za-zऀ-෿,]$", out) and re.match(r"[a-zऀ-෿]", page):
            out += " " + page
        else:
            out += ("\n\n" if out else "") + page
    return out.strip() + "\n"


@dataclass
class PageResult:
    index: int
    markdown: str = ""
    mean_conf: float | None = None
    error: str | None = None


def ocr_pages(ctx: ToolContext, path: Path, indices: list[int]) -> list[PageResult]:
    lim = ctx.limits
    images = [page_image(path, i, lim.ocr_dpi, lim.ocr_max_side_px) for i in indices]
    return ocr_images(ctx, indices, images, "pages")


def ocr_images(ctx: ToolContext, indices: list[int], images: list[tuple[bytes, str]], unit: str) -> list[PageResult]:
    """OCR prepared images in parallel, after checking the whole job fits the budget."""
    lim = ctx.limits
    uncached = [i for i, (data, _) in zip(indices, images, strict=True) if not ctx.client.is_cached(
        "ocr", {"table_format": "markdown", "max_tokens": None}, data)]
    remaining = ctx.client.ledger.remaining()
    fit = int((remaining or 0) // 0.20) if remaining is not None else len(uncached)
    hint = (f"The remaining budget covers about {fit} page(s): pass pages='1-{max(fit, 1)}' to read only "
            "those, or stop and report what was completed.") if unit == "pages" else (
            f"The remaining budget covers about {fit} picture(s); report that the pictures were not read.")
    ctx.require_budget(len(uncached) * 0.20, f"OCR of {len(uncached)} uncached {unit}", hint)

    def one(item: tuple[int, tuple[bytes, str]]) -> PageResult:
        index, (data, mime) = item
        try:
            try:
                res = ctx.ocr(data, mime)
            except ToolError as err:
                if err.details.get("ocr_reason") != "max_tokens":
                    raise
                res = ctx.ocr(data, mime, lim.ocr_max_tokens_retry)
        except ToolError as err:
            if err.code in ("budget_exceeded", "authentication_failed", "missing_configuration"):
                raise
            return PageResult(index, error=f"{err.code}: {err.message}")
        md, conf = blocks_to_markdown(res["content"], res["blocks"])
        return PageResult(index, md, conf)

    return ctx.pmap(one, list(zip(indices, images, strict=True)))


def read_office_document(ctx: ToolContext, p: Path, pages: str | None) -> OcrResult:
    """A .docx/.pptx: its text as it is, its pictures through Indic-OCR, in reading order."""
    doc = read_office(p)
    sections = doc.sections
    if pages and doc.kind == "pptx":
        sections = [sections[i] for i in parse_pages(pages, len(sections))]
    elif pages:
        ctx.warn("pages is ignored for Word files; the whole document was read.")
    pictures = [part for sec in sections for part in sec if isinstance(part, Picture)]
    prepared: dict[int, tuple[bytes, str]] = {}
    for i, pic in enumerate(pictures):
        try:
            data, mime, _ = image_bytes_for_ocr(pic.data, pic.name, ctx.limits.ocr_max_side_px)
            prepared[i] = (data, mime)
        except ToolError:
            doc.skipped_pictures.append(f"{pic.name} (could not be decoded)")
    results = ocr_images(ctx, list(prepared), list(prepared.values()), "pictures") if prepared else []
    by_picture = {r.index: r for r in results}
    out_parts: list[str] = []
    n = 0
    for sec in sections:
        for part in sec:
            if isinstance(part, str):
                out_parts.append(part)
                continue
            r = by_picture.get(n)
            n += 1
            if r and not r.error and r.markdown.strip():
                out_parts.append(r.markdown)
            elif r and r.error:
                ctx.warn(f"A picture in {p.name} could not be read: {r.error}")
    if doc.skipped_pictures:
        ctx.warn(f"{len(doc.skipped_pictures)} picture(s) in {p.name} were not read: "
                 + "; ".join(doc.skipped_pictures[:5]))
    combined = "\n\n".join(x.strip() for x in out_parts if x.strip())
    if not combined:
        raise ToolError("unsupported_media", f"No text was found in {p.name}.",
                        "The document is empty or holds only pictures that could not be read.")
    out = ctx.workspace.new_path(f"{p.stem}_text", ".md")
    out.write_text(combined + "\n", encoding="utf-8")
    g = guess_language(combined)
    read_ok = sum(1 for r in results if not r.error)
    ctx.workspace.register(out, kind="markdown", origin="extracted", tool="ocr_document",
                           model="indic-ocr" if read_ok else "", language=g.best or "",
                           source_path=str(p), pictures_read=read_ok)
    total = len(doc.sections) if doc.kind == "pptx" else 1
    return OcrResult(markdown_path=str(out), method="document", pictures_read=read_ok, pages_total=total,
                     pages_read=list(range(1, len(sections) + 1)), failed_pages=[], low_confidence_pages=[],
                     page_files=[], script=g.script, language_guess=g.best, chars=len(combined),
                     untrusted_preview=preview(combined, ctx.limits.preview_chars)[0])


def ocr_document(ctx: ToolContext, inp: OcrInput) -> OcrResult:
    p = ctx.workspace.resolve_input(inp.path)
    kind = kind_of(p)
    if kind == "document":
        return read_office_document(ctx, p, inp.pages)
    if kind not in ("pdf", "image"):
        raise ToolError("unsupported_media", f"{p.name} is a {kind} file, not an image, PDF or Office file.",
                        "Use read_text_file for text and transcribe_audio for audio.")
    total = pdf_page_count(p) if kind == "pdf" else 1
    indices = parse_pages(inp.pages, total) if kind == "pdf" else [0]
    results = ocr_pages(ctx, p, indices)

    page_dir = ctx.workspace.work_subdir(f"{p.stem}_pages")
    page_files, texts = [], []
    for r in results:
        if r.error:
            ctx.warn(f"Page {r.index + 1} failed: {r.error}")
            continue
        f = page_dir / f"page_{r.index + 1:03d}.md"
        f.write_text(r.markdown, encoding="utf-8")
        page_files.append(str(f))
        texts.append(r.markdown)
    failed = [r.index + 1 for r in results if r.error]
    if not texts:
        raise ToolError("upstream_error", f"OCR failed on every page of {p.name}.",
                        "The scan may be unreadable; report this rather than guessing its content.",
                        details={"failed_pages": failed})
    low = [r.index + 1 for r in results if not r.error and r.mean_conf is not None and r.mean_conf < 0.5]
    empty = [r.index + 1 for r in results if not r.error and not r.markdown.strip()]
    if low:
        ctx.warn(f"Low layout-detection confidence on pages {low}; their text may be unreliable.")
    if empty:
        ctx.warn(f"No text found on pages {empty}.")

    combined = join_pages(texts)
    out = ctx.workspace.new_path(f"{p.stem}_ocr", ".md")
    out.write_text(combined, encoding="utf-8")
    g = guess_language(combined)
    ctx.workspace.register(out, kind="markdown", origin="bodhan", tool="ocr_document",
                           model="indic-ocr", language=g.best or "", pages=len(texts))
    if g.ambiguous and g.note:
        ctx.warn(g.note)
    return OcrResult(markdown_path=str(out), pages_total=total, pages_read=[r.index + 1 for r in results
                     if not r.error], failed_pages=failed, low_confidence_pages=low + empty,
                     page_files=page_files, script=g.script, language_guess=g.best, chars=len(combined),
                     untrusted_preview=preview(combined, ctx.limits.preview_chars)[0])
