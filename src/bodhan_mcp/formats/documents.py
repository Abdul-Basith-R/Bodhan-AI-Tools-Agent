"""Word (.docx) and PowerPoint (.pptx) files.

Their own text is read straight from the file: it is text, not a picture of text, so no OCR is
involved. Pictures inside them (a scanned letter pasted into Word, a photographed notice on a
slide) are returned as images, in reading order, for Indic-OCR to read like any other photo.

Office files are zip archives of XML from an untrusted sender, so they are opened defensively:
caps on entry count, total size, part size and compression ratio (zip bombs), refusal of DTDs and
entities (entity-expansion attacks), and only the parts that hold body text are parsed. Headers,
footers, speaker notes, comments and deleted tracked changes are not read.
"""
from __future__ import annotations

import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.media import image_size

_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "v": "urn:schemas-microsoft-com:vml",
}
W, A, P, R, V = (f"{{{_NS[k]}}}" for k in ("w", "a", "p", "r", "v"))

MAX_ENTRIES = 5_000
MAX_TOTAL_BYTES = 300 * 1024 * 1024
MAX_PART_BYTES = 40 * 1024 * 1024
MAX_RATIO = 150            # uncompressed / compressed, for parts over 1 MB
MIN_PICTURE_SIDE = 150     # smaller pictures are icons and logos: not worth an OCR call
PICTURE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Picture:
    name: str
    data: bytes


Part = str | Picture


@dataclass
class OfficeText:
    """A document as sections (one for Word, one per slide for PowerPoint) of Markdown text and
    pictures in reading order."""

    kind: str
    sections: list[list[Part]]
    skipped_pictures: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p for sec in self.sections for p in sec if isinstance(p, str) and p.strip())

    @property
    def pictures(self) -> list[Picture]:
        return [p for sec in self.sections for p in sec if isinstance(p, Picture)]


def _bad(path: Path, why: str) -> ToolError:
    return ToolError("unsupported_media", f"{path.name} cannot be read: {why}.",
                     "Open it and save it again as .docx/.pptx, or export it as PDF.")


def _open(path: Path) -> zipfile.ZipFile:
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise _bad(path, "it is not a valid Office file (corrupt, or an old .doc/.ppt renamed)") from exc
    infos = zf.infolist()
    if len(infos) > MAX_ENTRIES:
        zf.close()
        raise _bad(path, f"it has {len(infos)} internal parts (limit {MAX_ENTRIES})")
    if sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
        zf.close()
        raise _bad(path, "it expands to more than 300 MB")
    for i in infos:
        if i.file_size > 1_000_000 and i.file_size > MAX_RATIO * max(1, i.compress_size):
            zf.close()
            raise _bad(path, "it is compressed suspiciously well (possible zip bomb)")
    return zf


def _read(zf: zipfile.ZipFile, name: str) -> bytes:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return b""
    if info.file_size > MAX_PART_BYTES:
        raise ToolError("unsupported_media", f"Part {name} is larger than 40 MB.", "Split the document.")
    with zf.open(info) as fh:
        data = fh.read(MAX_PART_BYTES + 1)
    if len(data) > MAX_PART_BYTES:
        raise ToolError("unsupported_media", f"Part {name} is larger than 40 MB.", "Split the document.")
    return data


def _xml(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    data = _read(zf, name)
    if not data:
        return None
    upper = data[:4096].upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in data.upper():
        raise ToolError("unsupported_media", "The file contains XML entity declarations, which Office "
                        "files never need; refused as unsafe.", "Export the document as PDF instead.")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ToolError("unsupported_media", f"Part {name} is corrupt XML.",
                        "Open and re-save the document, or export it as PDF.") from exc


def _rels(zf: zipfile.ZipFile, part: str) -> dict[str, str]:
    folder, base = posixpath.split(part)
    root = _xml(zf, posixpath.join(folder, "_rels", base + ".rels"))
    out: dict[str, str] = {}
    for rel in root if root is not None else []:
        target = rel.get("Target") or ""
        if rel.get("TargetMode") == "External" or not target:
            continue  # linked (not embedded) pictures are never fetched
        out[rel.get("Id", "")] = (target.lstrip("/") if target.startswith("/")
                                  else posixpath.normpath(posixpath.join(folder, target)))
    return out


class _Pictures:
    """Looks up embedded pictures by relationship id; each picture is returned once."""

    def __init__(self, zf: zipfile.ZipFile, doc: OfficeText) -> None:
        self.zf, self.doc, self.seen = zf, doc, set()

    def get(self, rels: dict[str, str], rid: str | None) -> Picture | None:
        target = rels.get(rid or "")
        if not target or target in self.seen:
            return None
        self.seen.add(target)
        name = posixpath.basename(target)
        if posixpath.splitext(target)[1].lower() not in PICTURE_EXT:
            self.doc.skipped_pictures.append(f"{name} (format not readable)")
            return None
        data = _read(self.zf, target)
        size = image_size(data)
        if size is None:
            self.doc.skipped_pictures.append(f"{name} (could not be decoded)")
            return None
        if min(size) < MIN_PICTURE_SIDE:
            return None  # an icon or logo
        return Picture(name, data)


def _table_markdown(rows: list[list[str]]) -> str:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [[c.replace("|", "\\|").replace("\n", " ").strip() for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows[1:]])


# ---- Word -----------------------------------------------------------------------------------
_HEADING = re.compile(r"^(title|heading\s*([1-9]))$", re.I)


def _docx_blocks(parent: ET.Element):
    for el in parent:
        if el.tag in (W + "p", W + "tbl"):
            yield el
        elif el.tag in (W + "sdt", W + "customXml", W + "sdtContent"):
            yield from _docx_blocks(el.find(W + "sdtContent") if el.tag == W + "sdt" else el)


def _docx_paragraph(p: ET.Element, rels: dict[str, str], pics: _Pictures) -> list[Part]:
    style = p.find(f"{W}pPr/{W}pStyle")
    style_id = (style.get(W + "val") or "") if style is not None else ""
    listed = p.find(f"{W}pPr/{W}numPr") is not None or style_id.lower().startswith("list")
    text: list[str] = []
    found: list[Part] = []
    for node in p.iter():
        if node.tag == W + "t":
            text.append(node.text or "")
        elif node.tag == W + "tab":
            text.append(" ")
        elif node.tag in (W + "br", W + "cr"):
            text.append("\n")
        elif node.tag == A + "blip":
            pic = pics.get(rels, node.get(R + "embed"))
            if pic:
                found.append(pic)
        elif node.tag == V + "imagedata":
            pic = pics.get(rels, node.get(R + "id"))
            if pic:
                found.append(pic)
    line = "".join(text).strip()
    parts: list[Part] = []
    if line:
        m = _HEADING.match(style_id.replace("-", ""))
        if m:
            level = 1 if m.group(1).lower() == "title" else min(int(m.group(2)) + 1, 4)
            line = "#" * level + " " + line.replace("\n", " ")
        elif listed:
            line = "- " + line
        parts.append(line)
    return parts + found


def read_docx(path: Path) -> OfficeText:
    with _open(path) as zf:
        root = _xml(zf, "word/document.xml")
        body = root.find(W + "body") if root is not None else None
        if body is None:
            raise _bad(path, "it has no document body")
        rels = _rels(zf, "word/document.xml")
        doc = OfficeText("docx", [[]])
        pics = _Pictures(zf, doc)
        lines = doc.sections[0]
        for el in _docx_blocks(body):
            if el.tag == W + "p":
                lines.extend(_docx_paragraph(el, rels, pics))
            else:
                rows = [[" ".join("".join(t.text or "" for t in para.iter(W + "t")) for para in tc.iter(W + "p"))
                         for tc in tr.findall(W + "tc")] for tr in el.findall(W + "tr")]
                table = _table_markdown(rows)
                if table:
                    lines.append(table)
        doc.sections[0] = _merge_list_lines(lines)
        return doc


def _merge_list_lines(parts: list[Part]) -> list[Part]:
    """Consecutive '- item' lines form one Markdown list block, not separate paragraphs."""
    out: list[Part] = []
    for part in parts:
        if isinstance(part, str) and part.startswith("- ") and out and isinstance(out[-1], str) \
                and out[-1].split("\n")[-1].startswith("- "):
            out[-1] = out[-1] + "\n" + part
        else:
            out.append(part)
    return out


# ---- PowerPoint -----------------------------------------------------------------------------
_SKIP_PLACEHOLDERS = {"sldNum", "dt", "ftr", "hdr"}


def _shape_text(sp: ET.Element) -> str:
    paras = []
    for para in sp.iter(A + "p"):
        bits = []
        for node in para.iter():
            if node.tag == A + "t":
                bits.append(node.text or "")
            elif node.tag == A + "br":
                bits.append("\n")
        line = "".join(bits).strip()
        if line:
            paras.append(line)
    return "\n".join(paras)


def _slide_parts(tree: ET.Element | None, rels: dict[str, str], pics: _Pictures) -> tuple[str, list[Part]]:
    title, parts = "", []
    for el in tree if tree is not None else []:
        if el.tag == P + "grpSp":
            sub_title, sub = _slide_parts(el, rels, pics)
            title = title or sub_title
            parts += sub
        elif el.tag == P + "sp":
            ph = el.find(f"{P}nvSpPr/{P}nvPr/{P}ph")
            ph_type = ph.get("type", "") if ph is not None else ""
            if ph_type in _SKIP_PLACEHOLDERS:
                continue
            text = _shape_text(el)
            if text and ph_type in ("title", "ctrTitle") and not title:
                title = text.replace("\n", " ")
            elif text:
                parts.append(text)
        elif el.tag == P + "graphicFrame":
            for tbl in el.iter(A + "tbl"):
                rows = [[_shape_text(tc) for tc in tr.findall(A + "tc")] for tr in tbl.findall(A + "tr")]
                table = _table_markdown(rows)
                if table:
                    parts.append(table)
        elif el.tag == P + "pic":
            blip = el.find(f".//{A}blip")
            pic = pics.get(rels, blip.get(R + "embed")) if blip is not None else None
            if pic:
                parts.append(pic)
    return title, parts


def read_pptx(path: Path) -> OfficeText:
    with _open(path) as zf:
        pres = _xml(zf, "ppt/presentation.xml")
        prels = _rels(zf, "ppt/presentation.xml")
        slides = [prels[s.get(R + "id", "")] for s in (pres.iter(P + "sldId") if pres is not None else [])
                  if s.get(R + "id", "") in prels]
        if not slides:
            slides = sorted((n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
        if not slides:
            raise _bad(path, "it has no slides")
        doc = OfficeText("pptx", [])
        pics = _Pictures(zf, doc)
        for i, part in enumerate(slides, 1):
            root = _xml(zf, part)
            tree = root.find(f"{P}cSld/{P}spTree") if root is not None else None
            title, parts = _slide_parts(tree, _rels(zf, part), pics)
            if title or parts:  # an empty slide adds nothing worth translating or reading aloud
                doc.sections.append([f"## {title or f'Slide {i}'}", *parts])
        return doc


def read_office(path: Path) -> OfficeText:
    ext = path.suffix.lower()
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pptx":
        return read_pptx(path)
    raise ToolError("unsupported_media", f"{path.name} is not a .docx or .pptx file.", "")
