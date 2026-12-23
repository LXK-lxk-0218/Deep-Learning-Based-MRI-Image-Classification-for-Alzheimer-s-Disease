"""Render captured terminal output as JPG figures for the report."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "docs" / "report_figures" / "raw"
OUT = ROOT / "docs" / "report_figures"

BG = (12, 12, 12)
BAR = (45, 45, 48)
BAR_TEXT = (230, 230, 230)
TEXT = (212, 212, 212)
DIM = (138, 138, 138)

MONO = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 24)
CJK = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
TITLE_FONT = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)

WIDTH = 1560
PAD = 30
LINE_H = 33
BAR_H = 58


def char_font(char: str):
    return MONO if ord(char) < 128 else CJK


def text_width(text: str) -> int:
    return int(sum(char_font(c).getlength(c) for c in text))


def wrap(text: str, limit: int) -> list[str]:
    if not text:
        return [""]
    lines: list[str] = []
    current = ""
    for char in text:
        candidate = current + char
        if text_width(candidate) > limit and current:
            lines.append(current)
            current = char
        else:
            current = candidate
    lines.append(current)
    return lines


def draw_line(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, fill) -> None:
    cursor = x
    for char in text:
        font = char_font(char)
        draw.text((cursor, y), char, font=font, fill=fill)
        cursor += font.getlength(char)


def render(entry: dict, target: Path) -> None:
    raw = (RAW / entry["file"]).read_text(encoding="utf-8")
    lines = raw.splitlines()
    title = lines[0].replace("TITLE: ", "")
    command = lines[1].replace("COMMAND: ", "")
    body = [line for line in lines[3:] if line.strip() != ""]

    rendered = [("> " + command, DIM)]
    for line in body:
        for piece in wrap(line, WIDTH - 2 * PAD):
            rendered.append((piece, TEXT))

    height = BAR_H + PAD + len(rendered) * LINE_H + PAD
    image = Image.new("RGB", (WIDTH, height), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, WIDTH, BAR_H], fill=BAR)
    draw.text((PAD, (BAR_H - 26) // 2), title, font=TITLE_FONT, fill=BAR_TEXT)

    y = BAR_H + PAD
    for text, color in rendered:
        draw_line(draw, PAD, y, text, color)
        y += LINE_H

    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "JPEG", quality=92)


def main() -> int:
    entries = json.loads((RAW / "index.json").read_text(encoding="utf-8"))
    for entry in entries:
        stem = Path(entry["file"]).stem
        target = OUT / f"{stem}.jpg"
        render(entry, target)
        print(f"rendered {target.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
