#!/usr/bin/env python3
"""Fetch 3GPP specs from the public archive and convert them to searchable Markdown.

Usage:
    python -I .claude/tools/fetch_3gpp.py 38.901 38.214 36.814
    python -I .claude/tools/fetch_3gpp.py --list            # show what is cached

Each spec lands in .claude/references/3gpp/<spec>/:
    <spec>-<ver>.zip      original archive (untrusted download)
    raw/                  extracted .docx files
    <spec>.md             converted text: headings as '#', tables as pipe rows,
                          equations flattened to their linear text (check the
                          .docx/PDF when an equation looks garbled)
    VERSION               the version code fetched (e.g. j50 = Rel-19, v19.5.0)

Stdlib only, so it runs in any interpreter. Pass --version to pin, e.g. --version i30.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ARCHIVE = "https://www.3gpp.org/ftp/Specs/archive/{series}_series/{spec}/"
ROOT = Path(__file__).resolve().parent.parent / "references" / "3gpp"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
UA = {"User-Agent": "spec-fetch/1.0"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def _ver_key(code: str) -> tuple:
    # 3-char code: major/technical/editorial, each base-36 (a=10 ... j=19, k=20)
    return tuple(int(c, 36) for c in code)


def latest_zip(spec: str, pin: str | None) -> tuple[str, str]:
    series = spec.split(".")[0]
    url = ARCHIVE.format(series=series, spec=spec)
    html = _get(url).decode("utf-8", "replace")
    stem = spec.replace(".", "")
    rx = re.compile(rf'href="([^"]*/{re.escape(stem)}-([0-9a-z]{{3}})\.zip)"')
    found = {v: u for u, v in rx.findall(html)}
    if not found:
        raise SystemExit(f"{spec}: no zips found at {url}")
    ver = pin or max(found, key=_ver_key)
    if ver not in found:
        raise SystemExit(f"{spec}: version {ver} not in {sorted(found, key=_ver_key)}")
    return ver, found[ver]


def _walk(node) -> str:
    """Linearise text, keeping sub/superscripts (Word runs and OMML) as _{..} / ^{..}."""
    tag = node.tag
    if tag in (W + "t", M + "t"):
        return node.text or ""
    if tag == W + "tab":
        return "\t"
    if tag in (W + "br", W + "cr"):
        return " "
    if tag == W + "r":
        va = node.find(f"{W}rPr/{W}vertAlign")
        txt = "".join(_walk(c) for c in node)
        if va is not None and txt.strip():
            v = va.get(W + "val")
            if v == "superscript":
                return "^{" + txt + "}"
            if v == "subscript":
                return "_{" + txt + "}"
        return txt
    if tag in (M + "sSup", M + "sSub", M + "sSubSup"):
        part = lambda n: "".join(_walk(c) for c in node.findall(M + n))
        s = part("e")
        if node.find(M + "sub") is not None:
            s += "_{" + part("sub") + "}"
        if node.find(M + "sup") is not None:
            s += "^{" + part("sup") + "}"
        return s
    if tag == M + "f":
        num = "".join(_walk(c) for c in node.findall(M + "num"))
        den = "".join(_walk(c) for c in node.findall(M + "den"))
        return f"({num})/({den})"
    if tag == M + "rad":
        return "sqrt(" + "".join(_walk(c) for c in node.findall(M + "e")) + ")"
    if tag in (W + "rPr", W + "pPr", M + "rPr", M + "ctrlPr"):
        return ""
    return "".join(_walk(c) for c in node)


def _text(el) -> str:
    return _walk(el).strip()


def docx_to_md(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    lines: list[str] = []
    for el in body:
        if el.tag == W + "p":
            txt = _text(el)
            if not txt:
                continue
            style = el.find(f"{W}pPr/{W}pStyle")
            sval = style.get(W + "val", "") if style is not None else ""
            m = re.match(r"(?i)heading\s*(\d)", sval)
            if m:
                lines.append("\n" + "#" * min(int(m.group(1)), 6) + " " + txt)
            elif sval.upper() in ("TH", "TF"):  # 3GPP table/figure title styles
                lines.append(f"\n**{txt}**")
            else:
                lines.append(txt)
        elif el.tag == W + "tbl":
            lines.append("")
            for tr in el.iter(W + "tr"):
                cells = [
                    "<br>".join(t for t in (_text(p) for p in tc.iter(W + "p")) if t).replace("|", "\\|")
                    for tc in tr.findall(W + "tc")
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def _convert_doc(raw: Path) -> list[Path]:
    """Old specs (Rel-9..14 TRs) ship as binary .doc; convert with headless LibreOffice."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    docs = sorted(raw.glob("*.doc"))
    if not soffice or not docs:
        return []
    subprocess.run([soffice, "--headless", "--norestore", "--convert-to", "docx", "--outdir", str(raw), *map(str, docs)],
                   check=False, capture_output=True, timeout=600)
    return sorted(raw.glob("*.docx"))


def fetch(spec: str, pin: str | None) -> None:
    ver, url = latest_zip(spec, pin)
    dest = ROOT / spec
    if (dest / "VERSION").exists() and (dest / "VERSION").read_text().strip() == ver:
        print(f"{spec}: {ver} already cached -> {dest / (spec + '.md')}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / Path(url).name
    print(f"{spec}: downloading {url}")
    zpath.write_bytes(_get(url))
    raw = dest / "raw"
    raw.mkdir(exist_ok=True)
    docs = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            base = Path(name).name  # flatten; never trust archive paths
            if base.lower().endswith(".docx") and base:
                (raw / base).write_bytes(z.read(name))
                docs.append(raw / base)
            elif base.lower().endswith(".doc") and base:
                (raw / base).write_bytes(z.read(name))
    if not docs:
        docs = _convert_doc(raw)
    if not docs:
        print(f"{spec}: no .docx and no LibreOffice to convert .doc; left in {raw}", file=sys.stderr)
        return
    md = [f"<!-- 3GPP {spec} version {ver}, source {url} -->\n"]
    for d in sorted(docs):
        md.append(docx_to_md(d))
    (dest / f"{spec}.md").write_text("\n".join(md))
    (dest / "VERSION").write_text(ver + "\n")
    print(f"{spec}: {ver} -> {dest / (spec + '.md')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--version")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.specs:
        for d in sorted(ROOT.glob("*/VERSION")):
            print(f"{d.parent.name:12s} {d.read_text().strip()}")
        return
    for s in a.specs:
        try:
            fetch(s, a.version)
        except Exception as e:  # keep going on the rest
            print(f"{s}: FAILED {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
