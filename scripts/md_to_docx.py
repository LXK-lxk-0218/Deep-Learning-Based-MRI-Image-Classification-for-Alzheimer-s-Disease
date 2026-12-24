"""Convert a simple Markdown document into a formatted DOCX."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

BODY_FONT = "宋体"
CODE_FONT = "Consolas"


def set_font(run, name: str, size: float, bold: bool = False, color=None) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def shade(paragraph, color: str = "F2F2F2") -> None:
    pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    pr.append(shd)


def add_body(doc: Document, text: str) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_after = Pt(6)
    run = para.add_run(text)
    set_font(run, BODY_FONT, 12)


def add_heading(doc: Document, text: str, level: int) -> None:
    para = doc.add_paragraph(style=f"Heading {level}")
    para.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    para.paragraph_format.space_after = Pt(6)
    run = para.add_run(text)
    size = {1: 16, 2: 14, 3: 12.5}.get(level, 12)
    set_font(run, BODY_FONT, size, bold=True)


def add_bullet(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="List Bullet")
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_after = Pt(3)
    run = para.add_run(text)
    set_font(run, BODY_FONT, 12)


def add_numbered(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="List Number")
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_after = Pt(3)
    run = para.add_run(text)
    set_font(run, BODY_FONT, 12)


def add_code(doc: Document, lines: list[str]) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.line_spacing = 1.05
    para.paragraph_format.space_before = Pt(4)
    para.paragraph_format.space_after = Pt(6)
    run = para.add_run("\n".join(lines))
    set_font(run, CODE_FONT, 9.5)
    shade(para)


def add_quote(doc: Document, text: str) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Pt(18)
    para.paragraph_format.line_spacing = 1.4
    run = para.add_run(text)
    set_font(run, BODY_FONT, 11, color=RGBColor(0x59, 0x59, 0x59))


def convert(source: Path, target: Path) -> int:
    doc = Document()
    lines = source.read_text(encoding="utf-8").splitlines()
    in_code = False
    code_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                add_code(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not line.strip():
            continue
        if line.startswith("### "):
            add_heading(doc, line[4:].strip(), 3)
        elif line.startswith("## "):
            add_heading(doc, line[3:].strip(), 2)
        elif line.startswith("# "):
            add_heading(doc, line[2:].strip(), 1)
        elif line.startswith("- "):
            add_bullet(doc, line[2:].strip())
        elif re.match(r"^\d+\. ", line):
            add_numbered(doc, re.sub(r"^\d+\. ", "", line).strip())
        elif line.startswith("> "):
            add_quote(doc, line[2:].strip())
        else:
            add_body(doc, line.strip())
    if in_code and code_lines:
        add_code(doc, code_lines)

    doc.core_properties.author = "答辩小组"
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(target)
    print(f"saved {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return convert(args.input, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
