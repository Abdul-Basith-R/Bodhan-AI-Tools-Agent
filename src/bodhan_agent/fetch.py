"""Links the user gives, downloaded by code before planning.

Only URLs the user typed (in --task or --files) are fetched, once, before the LLM sees anything.
The LLM has no fetch tool, so text inside a document can never make the agent contact a server:
there is no route for a prompt injection to send data out.

Every URL is checked: http(s) only; streaming and social sites are refused (their pages are
players, not files, and downloading from them breaks their terms); the host must resolve to public
addresses only (no localhost, LAN or cloud-metadata addresses), re-checked on every redirect; size
and time are capped. Google Drive, Docs, Slides and Dropbox share links are rewritten to their
direct-download form. A web page becomes Markdown of its main text, without navigation, hidden
elements or scripts.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from bodhan_mcp.formats.media import AUDIO_EXT, DOCUMENT_EXT, IMAGE_EXT, PDF_EXT, TEXT_EXT, VIDEO_EXT
from bodhan_mcp.workspace import safe_stem

URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.I)
MEDIA_EXT = AUDIO_EXT | VIDEO_EXT | IMAGE_EXT | PDF_EXT | DOCUMENT_EXT | TEXT_EXT

STREAMING_SITES = (
    "youtube.com", "youtu.be", "instagram.com", "facebook.com", "fb.watch", "tiktok.com", "twitter.com",
    "x.com", "threads.net", "vimeo.com", "dailymotion.com", "spotify.com", "soundcloud.com", "jiosaavn.com",
    "gaana.com", "wynk.in", "hotstar.com", "jiohotstar.com", "netflix.com", "primevideo.com", "zee5.com",
    "sonyliv.com", "mxplayer.in", "sharechat.com", "mojapp.in", "snapchat.com", "linkedin.com",
)

CONTENT_TYPES = {
    "application/pdf": ".pdf", "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
    "image/heic": ".heic", "image/heif": ".heif", "image/tiff": ".tiff", "image/gif": ".gif",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/ogg": ".ogg", "audio/opus": ".opus", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "audio/aac": ".aac",
    "audio/flac": ".flac", "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "video/3gpp": ".3gp", "text/plain": ".txt", "text/markdown": ".md", "text/csv": ".csv",
    "application/x-subrip": ".srt",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/html": ".html", "application/xhtml+xml": ".html",
}


# Sites such as Wikipedia refuse generic clients (HTTP 403) and ask for a descriptive User-Agent
# with a way to find out more; BODHAN_FETCH_USER_AGENT overrides it.
USER_AGENT = os.environ.get(
    "BODHAN_FETCH_USER_AGENT",
    "BodhanTaskAgent/0.2 (+https://github.com/topics/mcp; fetches one link its user typed) httpx/0.29")


class FetchError(Exception):
    pass


@dataclass
class Fetched:
    url: str
    path: Path | None = None
    error: str | None = None
    bytes: int = 0
    note: str = ""


def find_urls(text: str) -> list[str]:
    urls = [m.group(0).rstrip(".,;:!?)]}'\"") for m in URL_RE.finditer(text or "")]
    return list(dict.fromkeys(urls))


def is_url(value: str) -> bool:
    return bool(re.match(r"https?://", value.strip(), re.I))


def _host_is(host: str, sites: tuple[str, ...]) -> bool:
    return any(host == s or host.endswith("." + s) for s in sites)


def direct_link(url: str) -> str:
    """Share links -> the URL that returns the file itself."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host == "drive.google.com":
        m = re.search(r"/file/d/([\w-]+)", parts.path)
        file_id = m.group(1) if m else (parse_qs(parts.query).get("id") or [None])[0]
        if file_id:
            return f"https://drive.google.com/uc?export=download&id={file_id}"
    if host == "docs.google.com":
        m = re.match(r"/(document|presentation)/d/([\w-]+)", parts.path)
        if m:
            fmt = "docx" if m.group(1) == "document" else "pptx"
            return f"https://docs.google.com/{m.group(1)}/d/{m.group(2)}/export?format={fmt}"
    if _host_is(host, ("dropbox.com",)):
        q = parse_qs(parts.query)
        q["dl"] = ["1"]
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q, doseq=True), ""))
    return url


def public_resolver(host: str) -> list[str]:
    try:
        return [i[4][0] for i in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
    except socket.gaierror as exc:
        raise FetchError(f"the address {host} could not be found") from exc


def check_url(url: str, resolve: Callable[[str], list[str]] | None, allow_private: bool) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise FetchError("only http and https links can be downloaded")
    host = (parts.hostname or "").lower()
    if not host:
        raise FetchError("the link has no host name")
    if _host_is(host, STREAMING_SITES):
        raise FetchError(f"{host} is a streaming or social media site; its pages are players, not files, and "
                         "downloading from it is not supported. Download the video or audio file yourself and "
                         "pass the file")
    if allow_private:
        return
    for addr in (resolve or public_resolver)(host):
        ip = ipaddress.ip_address(addr.split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise FetchError(f"{host} points to a private or local network address, which is never fetched")


def _extension(url: str, content_type: str, disposition: str, head: bytes) -> str | None:
    m = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", disposition or "", re.I)
    for name in ([unquote(m.group(1))] if m else []) + [unquote(urlsplit(url).path)]:
        ext = Path(name).suffix.lower()
        if ext in MEDIA_EXT:
            return ext
    if content_type in CONTENT_TYPES:
        return CONTENT_TYPES[content_type]
    if head.startswith(b"%PDF"):
        return ".pdf"
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return ".wav"
    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3"):
        return ".mp3"
    if head[4:8] == b"ftyp":
        return ".mp4"
    return None


# ---- HTML to Markdown -----------------------------------------------------------------------
_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "button",
              "iframe", "template", "select", "object", "canvas", "dialog"}
_SKIP_CLASSES = {"navbox", "reflist", "references", "reference", "mw-references-wrap", "mw-cite-backlink",
                 "navbar", "shortdescription", "mw-jump-link", "mw-editsection", "toc", "sidebar", "infobox",
                 "catlinks",
                 "noprint", "metadata", "ambox", "hatnote", "cookie", "advert", "ads", "share", "social",
                 "breadcrumb", "related", "comments", "newsletter", "subscribe", "menu", "navigation", "footer",
                 "header", "sr-only", "visually-hidden", "hidden"}
_SKIP_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog"}
_MAIN_IDS = {"mw-content-text", "content", "main-content", "main", "article", "article-body", "story-body"}
_BLOCKS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article", "blockquote",
           "pre", "dd", "dt", "figcaption", "td", "th", "main", "ul", "ol", "table"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "area", "base", "col", "embed", "source", "track", "wbr"}


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool, bool]] = []   # (tag, skip, main)
        self.blocks: list[tuple[str, bool]] = []        # (markdown line, inside main content)
        self.buf: list[str] = []
        self.prefix = ""
        self.title = ""
        self._in_title = False

    def _skipping(self) -> bool:
        return any(s for _, s, _ in self.stack)

    def _main(self) -> bool:
        return any(m for _, _, m in self.stack)

    def _flush(self) -> None:
        text = " ".join("".join(self.buf).split())
        self.buf = []
        if text:  # a prefix waits for its text: <li><p>item</p></li> keeps its bullet
            self.blocks.append((self.prefix + text, self._main()))
            self.prefix = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        if tag in _BLOCKS or tag == "br":
            self._flush()
        if tag in _VOID:
            return
        classes = set(a.get("class", "").lower().split())
        hidden = ("hidden" in a or a.get("aria-hidden") == "true"
                  or re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", a.get("style", ""), re.I))
        skip = (tag in _SKIP_TAGS or bool(classes & _SKIP_CLASSES) or a.get("role", "") in _SKIP_ROLES
                or bool(hidden))
        main = tag in ("main", "article") or a.get("id", "").lower() in _MAIN_IDS
        self.stack.append((tag, skip, main))
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.prefix = "#" * min(int(tag[1]), 3) + " "
        elif tag == "li":
            self.prefix = "- "

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in _BLOCKS:
            self._flush()
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
            return
        if not self._skipping():
            self.buf.append(data)


def html_to_markdown(html: str) -> tuple[str, str]:
    """(title, Markdown of the page's main text)."""
    ex = _Extractor()
    ex.feed(html)
    ex.close()
    ex._flush()
    main = [b for b, in_main in ex.blocks if in_main]
    chosen = main if sum(len(b) for b in main) > 400 else [b for b, _ in ex.blocks]
    lines: list[str] = []
    for b in chosen:
        if len(b) < 3 or (lines and lines[-1] == b):
            continue
        lines.append(b)
    out = ""
    for line in lines:  # list items stay together; everything else is its own paragraph
        sep = "\n" if line.startswith("- ") and out.split("\n")[-1].startswith("- ") else "\n\n"
        out += (sep if out else "") + line
    return " ".join(ex.title.split()), out.strip()


# ---- download -------------------------------------------------------------------------------
def _size(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 1e6 else f"{n / 1e3:.0f} KB"


def _unique(dest: Path, stem: str, ext: str) -> Path:
    path, n = dest / f"{stem}{ext}", 1
    while path.exists():
        n += 1
        path = dest / f"{stem}_{n}{ext}"
    return path


def fetch_url(url: str, dest: Path, *, max_bytes: int = 100 * 1024 * 1024, timeout_s: float = 90.0,
              allow_private: bool = False, transport: httpx.BaseTransport | None = None,
              resolve: Callable[[str], list[str]] | None = None) -> Fetched:
    target = direct_link(url)
    started = time.monotonic()
    try:
        with httpx.Client(timeout=min(30.0, timeout_s), follow_redirects=False, transport=transport,
                          headers={"User-Agent": USER_AGENT, "Accept": "*/*"}) as http:
            current = target
            for _hop in range(6):
                check_url(current, resolve, allow_private)
                with http.stream("GET", current) as resp:
                    if resp.is_redirect and resp.headers.get("location"):
                        current = urljoin(current, resp.headers["location"])
                        continue
                    if resp.status_code >= 400:
                        raise FetchError(f"the server answered HTTP {resp.status_code}"
                                         + (" (it may not be shared publicly, or the site refuses automated "
                                            "downloads; save the page as PDF and pass the file)"
                                            if resp.status_code in (401, 403) else ""))
                    length = int(resp.headers.get("content-length") or 0)
                    if length > max_bytes:
                        raise FetchError(f"the file is {_size(length)}, larger than the {_size(max_bytes)} limit")
                    data = bytearray()
                    for chunk in resp.iter_bytes():
                        data += chunk
                        if len(data) > max_bytes:
                            raise FetchError(f"the file is larger than the {_size(max_bytes)} limit")
                        if time.monotonic() - started > timeout_s:
                            raise FetchError(f"the download took longer than {timeout_s:.0f} s")
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    disposition = resp.headers.get("content-disposition", "")
                    charset = resp.charset_encoding or "utf-8"
                    break
            else:
                raise FetchError("too many redirects")
    except httpx.HTTPError as exc:
        return Fetched(url, error=f"could not download it ({type(exc).__name__})")
    except FetchError as exc:
        return Fetched(url, error=str(exc))

    blob = bytes(data)
    ext = _extension(current, ctype, disposition, blob[:16])
    host = (urlsplit(url).hostname or "link").lower()
    looks_html = blob[:512].lstrip().lower().startswith((b"<!doctype html", b"<html"))
    if ext in (".html", ".htm") or (looks_html and ext not in (".txt", ".md", ".csv", ".srt")):
        # also a login or error page served where a file was expected
        if host in ("drive.google.com", "docs.google.com"):
            return Fetched(url, error="Google did not return the file: it is probably not shared publicly, or too "
                                      "large for a direct download. Download it and pass the file")
        title, text = html_to_markdown(blob.decode(charset, errors="replace"))
        if len(text) < 200:
            return Fetched(url, error="the page has almost no readable text (it may need JavaScript or a login). "
                                      "Save it as PDF and pass the file")
        note = ""
        if len(text) > 100_000:
            text, note = text[:100_000], "page text cut to its first 100,000 characters"
        path = _unique(dest, safe_stem(f"{host}_{Path(urlsplit(url).path).stem or 'page'}"), ".md")
        path.write_text((f"# {title}\n\n" if title else "") + text + "\n", encoding="utf-8")
        return Fetched(url, path=path, bytes=len(blob), note=note or "web page converted to text")
    if ext is None:
        return Fetched(url, error=f"the link returned a file type that is not supported ({ctype or 'unknown'})")
    path = _unique(dest, safe_stem(Path(unquote(urlsplit(current).path)).stem or "download"), ext)
    path.write_bytes(blob)
    return Fetched(url, path=path, bytes=len(blob))
