"""Find links inside an email (Phase 7).

Simple idea: an email is just text. We search it for things that look like
links (http://..., https://..., www....) and for HTML links <a href="...">.
We NEVER open or visit these links - we only read them as text.
"""
from __future__ import annotations

import html
import re

from src.preprocessing import URL_RE, get_domain, normalize_url

HREF_RE = re.compile(r"""(?is)<a\b[^>]*?(?<![\w-])href\s*=\s*(?:["']\s*)?([^"'\s>]+)["']?[^>]*>(.*?)</a\s*>""")
_WEB_LINK_RE = re.compile(r"(?i)^(?:https?:[/\\]+|[/\\]{2}|www\.)")  # browsers read "\\" as "/"
_TAG_RE = re.compile(r"(?s)<[^>]+>")
_TRAILING = ".,;:!?)]}'\">"
# Letters from any language, and the dots browsers accept in host names ("。" "．" "｡"),
# so look-alike link text such as "pаypal.com" (Cyrillic "а") is still checked.
_LABEL = r"(?:[^\W_]|-)+"
_LOOKS_LIKE_DOMAIN = re.compile(
    rf"(?i)^(?:https?://)?(?:www\.)?{_LABEL}(?:[.。．｡]{_LABEL})+(?::\d+)?(?:[/?#]\S*)?$"
)
_INVISIBLE_RE = re.compile("[\\u00ad\\u200b-\\u200f\\u2060\\ufeff]")  # zero-width characters, soft hyphen
MAX_URLS = 50


def defang(text: str) -> str:
    """Undo common link hiding tricks: hxxp:// -> http://, example[.]com or example[dot]com -> example.com."""
    text = re.sub(r"(?i)\b(h(?:xx|tt)ps?)\[:\]//", r"\1://", text)
    text = re.sub(r"(?i)\bhxxp(s?)://", r"http\1://", text)
    return re.sub(r"(?i)\[(?:\.|dot)\]|\((?:\.|dot)\)|\{(?:\.|dot)\}", ".", text)


def _href(m: re.Match) -> str:
    """The link target as the mail client sees it: HTML entities decoded (&#104;ttp -> http, &amp; -> &)."""
    return html.unescape(m.group(1)).strip()


def extract_urls(text: str, max_urls: int = MAX_URLS) -> list[str]:
    """Return unique URLs found in the text, in the order they appear."""
    text = defang(str(text))
    found = []
    for m in HREF_RE.finditer(text):
        href = _href(m)
        if _WEB_LINK_RE.match(href):
            found.append(href)
    for m in URL_RE.finditer(text):
        found.append(html.unescape(m.group(0)))
    out, seen = [], set()
    for u in found:
        u = u.rstrip(_TRAILING)
        key = normalize_url(u)
        if len(key) > 3 and key not in seen:
            seen.add(key)
            out.append(u)
        if len(out) >= max_urls:
            break
    return out


def find_link_mismatches(text: str) -> list[dict]:
    """Find HTML links whose visible text shows one website but point to another.

    Example: <a href="http://evil.xyz">www.paypal.com</a>  -> classic phishing trick.
    """
    mismatches = []
    for m in HREF_RE.finditer(defang(str(text))):
        href = _href(m)
        shown = _INVISIBLE_RE.sub("", html.unescape(_TAG_RE.sub("", m.group(2)))).strip().rstrip(_TRAILING)
        if not shown or not _LOOKS_LIKE_DOMAIN.match(shown):
            continue
        if not _WEB_LINK_RE.match(href):
            continue
        if get_domain(shown) != get_domain(href):
            mismatches.append({"shown": shown[:200], "actual": href[:500]})
    return mismatches
