"""Word, PowerPoint and HEIC inputs, plus refusals for files no tool should open."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from bodhan_mcp.errors import ToolError
from bodhan_mcp.formats.documents import read_office
from bodhan_mcp.formats.media import image_for_ocr
from bodhan_mcp.registry import BY_NAME
from bodhan_mcp.tools.context import ToolContext, run_tool

docx = pytest.importorskip("docx")
pptx = pytest.importorskip("pptx")



def call(ctx: ToolContext, name: str, **args) -> dict:
    return run_tool(BY_NAME[name], ctx, args)


def picture(path: Path, size: tuple[int, int] = (600, 300)) -> Path:
    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((20, 20), "scan", fill="black")
    img.save(path)
    return path


def make_docx(folder: Path) -> Path:
    from docx.shared import Inches

    d = docx.Document()
    d.add_heading("Ward meeting minutes", 0)
    d.add_heading("Attendees", level=1)
    d.add_paragraph("Ravi from Hyderabad chaired the meeting on 4 December.")
    d.add_paragraph("Water supply", style="List Bullet")
    d.add_paragraph("Road repair", style="List Bullet")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Item", "Cost | Rs"
    t.cell(1, 0).text, t.cell(1, 1).text = "Pipes", "4500"
    d.add_picture(str(picture(folder / "scan.png")), width=Inches(3))
    d.add_picture(str(picture(folder / "icon.png", (32, 32))))
    d.add_paragraph("Next meeting on 11 January.")
    path = folder / "minutes.docx"
    d.save(path)
    return path


def make_pptx(folder: Path) -> Path:
    from pptx.util import Inches

    pr = pptx.Presentation()
    s = pr.slides.add_slide(pr.slide_layouts[1])
    s.shapes.title.text = "Health camp"
    s.placeholders[1].text = "Free checkups\nBring your ID card"
    s2 = pr.slides.add_slide(pr.slide_layouts[5])
    s2.shapes.title.text = "Notice photo"
    s2.shapes.add_picture(str(picture(folder / "notice.png")), Inches(1), Inches(2))
    pr.slides.add_slide(pr.slide_layouts[6])  # empty slide
    path = folder / "deck.pptx"
    pr.save(path)
    return path


def test_docx_text_structure_and_pictures(tmp_path) -> None:
    doc = read_office(make_docx(tmp_path))
    text = doc.text
    assert text.startswith("# Ward meeting minutes\n\n## Attendees")
    assert "- Water supply\n- Road repair" in text
    assert "| Item | Cost \\| Rs |" in text and "| Pipes | 4500 |" in text
    assert len(doc.pictures) == 1  # the 32 px icon is skipped
    order = [p if isinstance(p, str) else "<pic>" for p in doc.sections[0]]
    assert order.index("<pic>") == len(order) - 2  # the picture sits where it was in the document


def test_pptx_slides_titles_and_empty_slide(tmp_path) -> None:
    doc = read_office(make_pptx(tmp_path))
    assert len(doc.sections) == 2
    assert doc.sections[0][0] == "## Health camp" and "Bring your ID card" in doc.sections[0][1]
    assert len(doc.pictures) == 1


def test_ocr_document_reads_docx_and_ocrs_only_its_picture(ctx, fake_api) -> None:
    src = make_docx(ctx.workspace.input_roots[0])
    fake_api.ocr_pages = ["Text inside the scanned picture."]
    r = call(ctx, "ocr_document", path=str(src))
    assert r["ok"], r
    d = r["data"]
    assert d["method"] == "document" and d["pictures_read"] == 1
    assert r["cost_inr"] == pytest.approx(0.20)
    text = Path(d["markdown_path"]).read_text(encoding="utf-8")
    assert text.index("| Pipes | 4500 |") < text.index("Text inside the scanned picture.") < text.index("Next meeting")
    art = ctx.workspace.provenance(d["markdown_path"])
    assert art.origin == "extracted" and art.model == "indic-ocr"


def test_ocr_document_pptx_pages_select_slides(ctx, fake_api) -> None:
    src = make_pptx(ctx.workspace.input_roots[0])
    r = call(ctx, "ocr_document", path=str(src), pages="1")
    assert r["ok"] and r["data"]["pictures_read"] == 0 and r["cost_inr"] == 0
    assert "Notice photo" not in Path(r["data"]["markdown_path"]).read_text(encoding="utf-8")
    assert fake_api.count("/v1/chat/completions") == 0


def test_inspect_document_and_refusals(ctx) -> None:
    root = ctx.workspace.input_roots[0]
    info = call(ctx, "inspect_media", path=str(make_docx(root)))["data"]
    assert info["kind"] == "document" and info["pictures"] == 1 and info["chars"] > 50
    (root / "empty.txt").write_bytes(b"")
    r = call(ctx, "inspect_media", path=str(root / "empty.txt"))
    assert r["error"]["code"] == "unsupported_media" and "empty" in r["error"]["message"]
    (root / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0 legacy")
    r = call(ctx, "inspect_media", path=str(root / "old.doc"))
    assert ".docx" in r["error"]["message"]


def test_unsafe_or_corrupt_office_files_are_refused(tmp_path) -> None:
    fake = tmp_path / "renamed.docx"
    fake.write_bytes(b"not a zip at all")
    with pytest.raises(ToolError) as e:
        read_office(fake)
    assert e.value.code == "unsupported_media"

    evil = tmp_path / "entities.docx"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
                   '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                   '<w:body><w:p><w:r><w:t>&a;</w:t></w:r></w:p></w:body></w:document>')
    with pytest.raises(ToolError, match="entity"):
        read_office(evil)

    bomb = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", b"<a>" + b" " * 20_000_000 + b"</a>")
    with pytest.raises(ToolError, match="zip bomb"):
        read_office(bomb)


def test_heic_photo_is_sent_as_jpeg(ctx, fake_api) -> None:
    pytest.importorskip("pillow_heif")
    import pillow_heif

    pillow_heif.register_heif_opener()
    src = ctx.workspace.input_roots[0] / "IMG_0042.HEIC"
    Image.new("RGB", (800, 600), "white").save(src, format="HEIF")
    data, mime, size = image_for_ocr(src)
    assert mime == "image/jpeg" and size == (800, 600)
    assert Image.open(io.BytesIO(data)).format == "JPEG"
    r = call(ctx, "ocr_document", path=str(src))
    assert r["ok"] and r["data"]["pages_read"] == [1]
