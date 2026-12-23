"""Rebuild the defense deck: fix numbering and add three evidence slides.

Run with the project's Python 3.13.5:

    py -3.13 scripts/build_defense_deck.py --input <original.pptx> --output <v2.pptx>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

NAVY = RGBColor(0x23, 0x4B, 0x80)
DARK = RGBColor(0x1A, 0x33, 0x58)
INK = RGBColor(0x26, 0x28, 0x2E)
MUTED = RGBColor(0x5F, 0x66, 0x70)
CARD = RGBColor(0xF2, 0xF6, 0xFB)
CARD2 = RGBColor(0xE8, 0xF0, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xC9, 0xD8, 0xEA)
FONT = "微软雅黑"

SLIDE_W = 12192000
SLIDE_H = 6858000
LEFT = 658368
CONTENT_W = 10881360
RIGHT = LEFT + CONTENT_W
PAGE_RE = re.compile(r"^\d{2}\s*/\s*\d{2}$")


def set_font(run, size: float, bold: bool = False, color: RGBColor = INK) -> None:
    font = run.font
    font.size = Pt(size)
    font.bold = bold
    font.name = FONT
    font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        element = rpr.find(qn(tag))
        if element is None:
            element = rpr.makeelement(qn(tag), {"typeface": FONT})
            rpr.append(element)
        else:
            element.set("typeface", FONT)


def add_text(slide, x, y, w, h, paras, *, anchor=MSO_ANCHOR.TOP, wrap=True):
    box = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    frame = box.text_frame
    frame.word_wrap = wrap
    frame.vertical_anchor = anchor
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, spec in enumerate(paras):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = spec.get("align", PP_ALIGN.LEFT)
        paragraph.line_spacing = spec.get("line_spacing", 1.2)
        if spec.get("space_after") is not None:
            paragraph.space_after = Emu(int(spec["space_after"]))
        run = paragraph.add_run()
        run.text = spec["text"]
        set_font(
            run,
            spec.get("size", 12.5),
            spec.get("bold", False),
            spec.get("color", INK),
        )
    return box


def add_rect(slide, x, y, w, h, fill, *, line=None, shape=MSO_SHAPE.RECTANGLE):
    rect = slide.shapes.add_shape(shape, Emu(x), Emu(y), Emu(w), Emu(h))
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill
    if line is None:
        rect.line.fill.background()
    else:
        rect.line.color.rgb = line
        rect.line.width = Pt(0.75)
    rect.shadow.inherit = False
    return rect


def chrome(slide, section: str, title: str) -> None:
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, WHITE)
    add_rect(slide, 0, 0, 201168, SLIDE_H, NAVY)
    add_rect(slide, LEFT, 365760, 502920, 50292, NAVY)
    add_text(
        slide,
        1261872,
        256032,
        7315200,
        274320,
        [{"text": section, "size": 11.5, "bold": True, "color": NAVY, "line_spacing": 1.25}],
    )
    add_text(
        slide,
        LEFT,
        640080,
        CONTENT_W,
        566928,
        [{"text": title, "size": 28, "bold": True, "color": DARK, "line_spacing": 1.25}],
    )
    add_rect(slide, LEFT, 1335024, CONTENT_W, 20116, CARD2)
    add_text(
        slide,
        LEFT,
        6419088,
        5486400,
        237744,
        [
            {
                "text": "阿尔茨海默病 MRI 图像分类 · 课程答辩",
                "size": 10,
                "color": MUTED,
                "line_spacing": 1.25,
            }
        ],
    )
    add_text(
        slide,
        10058400,
        6419088,
        1463040,
        237744,
        [
            {
                "text": "00 / 12",
                "size": 10,
                "color": MUTED,
                "align": PP_ALIGN.RIGHT,
                "line_spacing": 1.25,
            }
        ],
    )


def so_what(slide, text: str) -> None:
    add_rect(slide, LEFT, 5806440, CONTENT_W, 475488, CARD2)
    add_text(
        slide,
        868680,
        5916168,
        10424160,
        292608,
        [{"text": text, "size": 13.5, "bold": True, "color": NAVY, "line_spacing": 1.25}],
    )


def card(slide, x, y, w, h, *, fill=CARD) -> None:
    add_rect(slide, x, y, w, h, fill)
    add_rect(slide, x, y, 50292, h, NAVY)


def build_architecture_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(slide, "03 · 架构与流程", "依赖只向下：从原始文件到预测结果")

    rows = [
        ("入口层", "只解析参数", ["统一命令行 cli.py", "commands/ 自动发现"]),
        (
            "流程层",
            "串起部件",
            ["数据流水线 prepare", "训练 train", "评估 evaluate", "推理 predict"],
        ),
        (
            "能力层",
            "可单独测试",
            ["data 子包", "models 模型库", "model_io 模型包", "metrics 指标"],
        ),
        (
            "基础层",
            "不碰业务",
            ["common：路径 / 严格 YAML / schema / 计时 / 运行目录 / 注册表"],
        ),
        (
            "包外",
            "配置与产物",
            ["configs", "data/processed 快照", "runs 运行记录", "reports 报告"],
        ),
    ]
    chip_x = LEFT
    chip_w = 1_250_000
    band_x = LEFT + 1_350_000
    band_w = CONTENT_W - 1_350_000
    row_h = 560_000
    for index, (name, role, pills) in enumerate(rows):
        y = 1_600_000 + index * 760_000
        add_rect(slide, chip_x, y, chip_w, row_h, NAVY)
        add_text(
            slide,
            chip_x,
            y + 90_000,
            chip_w,
            row_h - 120_000,
            [
                {"text": name, "size": 13, "bold": True, "color": WHITE, "align": PP_ALIGN.CENTER},
                {"text": role, "size": 8.5, "color": WHITE, "align": PP_ALIGN.CENTER},
            ],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        add_rect(slide, band_x, y, band_w, row_h, CARD)
        gap = 100_000
        usable = band_w - 200_000
        pill_w = int((usable - (len(pills) - 1) * gap) / len(pills))
        for position, label in enumerate(pills):
            px = band_x + 100_000 + position * (pill_w + gap)
            add_rect(slide, px, y + 90_000, pill_w, 380_000, WHITE, line=BORDER)
            add_text(
                slide,
                px + 110_000,
                y + 90_000,
                pill_w - 140_000,
                380_000,
                [{"text": label, "size": 11.5, "color": INK}],
                anchor=MSO_ANCHOR.MIDDLE,
            )

    add_text(
        slide,
        LEFT,
        5_280_000,
        CONTENT_W,
        300_000,
        [
            {
                "text": "训练写模型包；评估与推理经 model_io 读包，互不导入训练（架构测试守住）。",
                "size": 12,
                "color": MUTED,
            }
        ],
    )
    so_what(slide, "所以呢  ·  每一层只依赖下一层，换模型、换检查都不碰上面的调用方。")


def build_metric_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(slide, "04 · 结果与主指标", "主指标落点：Mild_Demented 召回 0.9926")

    left_x = LEFT
    left_w = 5_050_000
    right_x = LEFT + 5_300_000
    right_w = RIGHT - right_x
    card(slide, left_x, 1_627_632, left_w, 3_150_000)
    add_text(
        slide,
        left_x + 220_000,
        1_790_000,
        left_w - 440_000,
        260_000,
        [{"text": "Mild_Demented 召回率（resnet18 · test）", "size": 12, "color": MUTED}],
    )
    add_text(
        slide,
        left_x + 200_000,
        2_040_000,
        left_w - 400_000,
        900_000,
        [{"text": "0.992593", "size": 46, "bold": True, "color": NAVY, "line_spacing": 1.0}],
    )
    add_text(
        slide,
        left_x + 220_000,
        2_950_000,
        left_w - 440_000,
        300_000,
        [{"text": "135 张里判对 134 张", "size": 14, "color": INK}],
    )
    add_text(
        slide,
        left_x + 220_000,
        3_330_000,
        left_w - 440_000,
        260_000,
        [{"text": "precision 0.978102 · F1 0.985294", "size": 11.5, "color": MUTED}],
    )
    add_text(
        slide,
        left_x + 220_000,
        3_700_000,
        left_w - 440_000,
        620_000,
        [
            {
                "text": "每类召回：Non 0.987500 ｜ Very_Mild 0.985119 ｜ Mild 0.992593",
                "size": 11.5,
                "color": MUTED,
            }
        ],
    )
    add_text(
        slide,
        left_x + 220_000,
        4_320_000,
        left_w - 440_000,
        260_000,
        [{"text": "漏判只发生在 Mild→Non 1 张、Mild→Very_Mild 0 张。", "size": 11.5, "color": INK}],
    )

    card(slide, right_x, 1_627_632, right_w, 3_150_000, fill=CARD2)
    add_text(
        slide,
        right_x + 220_000,
        1_780_000,
        right_w - 440_000,
        280_000,
        [{"text": "混淆矩阵 · 行=真实，列=预测", "size": 13, "bold": True, "color": DARK}],
    )
    grid_x = right_x + 220_000
    grid_w = right_w - 440_000
    label_w = 1_520_000
    col_w = int((grid_w - label_w) / 3)
    header_y = 2_160_000
    headers = ["Non", "Very_Mild", "Mild"]
    add_rect(slide, grid_x, header_y, label_w, 400_000, DARK)
    add_text(
        slide,
        grid_x,
        header_y,
        label_w,
        400_000,
        [{"text": "真实 \\ 预测", "size": 9, "color": WHITE, "align": PP_ALIGN.CENTER}],
        anchor=MSO_ANCHOR.MIDDLE,
    )
    for index, header in enumerate(headers):
        hx = grid_x + label_w + index * col_w
        add_rect(slide, hx, header_y, col_w, 400_000, DARK)
        add_text(
            slide,
            hx,
            header_y,
            col_w,
            400_000,
            [{"text": header, "size": 9.5, "bold": True, "color": WHITE, "align": PP_ALIGN.CENTER}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
    matrix = [
        ("Non_Demented", [474, 5, 1]),
        ("Very_Mild", [3, 331, 2]),
        ("Mild_Demented", [1, 0, 134]),
    ]
    for row_index, (label, values) in enumerate(matrix):
        y = 2_560_000 + row_index * 430_000
        add_rect(slide, grid_x, y, label_w, 430_000, WHITE, line=BORDER)
        add_text(
            slide,
            grid_x + 60_000,
            y,
            label_w - 100_000,
            430_000,
            [{"text": label, "size": 9, "color": INK}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        for col_index, value in enumerate(values):
            cx = grid_x + label_w + col_index * col_w
            diagonal = col_index == row_index
            add_rect(slide, cx, y, col_w, 430_000, CARD2 if diagonal else WHITE, line=BORDER)
            add_text(
                slide,
                cx,
                y,
                col_w,
                430_000,
                [
                    {
                        "text": str(value),
                        "size": 14 if diagonal else 12,
                        "bold": diagonal,
                        "color": NAVY if diagonal else INK,
                        "align": PP_ALIGN.CENTER,
                    }
                ],
                anchor=MSO_ANCHOR.MIDDLE,
            )
    add_text(
        slide,
        grid_x,
        4_020_000,
        grid_w,
        560_000,
        [
            {
                "text": "Non = Non_Demented；Very_Mild = Very_Mild_Demented；",
                "size": 9,
                "color": MUTED,
            },
            {"text": "Mild = Mild_Demented。对角线为正确分类。", "size": 9, "color": MUTED},
        ],
    )

    card(slide, LEFT, 4_950_000, 5_050_000, 760_000)
    add_text(
        slide,
        LEFT + 220_000,
        5_020_000,
        4_600_000,
        240_000,
        [{"text": "为什么主指标是宏 F1", "size": 12, "bold": True, "color": DARK}],
    )
    add_text(
        slide,
        LEFT + 220_000,
        5_300_000,
        4_600_000,
        380_000,
        [{"text": "三类等权；多数类准确率 0.5047 会掩盖少数类。", "size": 10.5, "color": INK}],
    )
    card(slide, right_x, 4_950_000, right_w, 760_000, fill=CARD2)
    add_text(
        slide,
        right_x + 220_000,
        5_020_000,
        right_w - 440_000,
        240_000,
        [{"text": "test 只用一次", "size": 12, "bold": True, "color": DARK}],
    )
    add_text(
        slide,
        right_x + 220_000,
        5_300_000,
        right_w - 440_000,
        380_000,
        [{"text": "早停与选型只看 val；这里只是最终报告。", "size": 10.5, "color": INK}],
    )
    so_what(slide, "所以呢  ·  宏 F1 背后的真实落点是少数类召回，而不是总分。")


def build_change_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(slide, "05 · 工程质量与现场应变", "现场变更：只新增文件或改配置，调用方不动")

    columns = [2_750_000, 4_050_000, 2_900_000, 1_181_360]
    header = ["现场变更", "只改 / 只加", "验证命令", "预计耗时"]
    rows = [
        (
            "加一个新模型",
            "新增 models/zoo/*.py；models.yaml 一段；train/*.yaml",
            "mri-cls catalog；train --epochs 1",
            "约 2 分钟",
        ),
        (
            "换数据组织形式",
            "dataset.yaml 的 layout.type（4 种布局已支持）",
            "mri-cls prepare",
            "约 10 秒",
        ),
        (
            "加一项检查",
            "新增 data/checks/<name>/；dataset.yaml 一项",
            "mri-cls prepare，看 checks.md",
            "约 10 秒",
        ),
        (
            "换划分方式或比例",
            "dataset.yaml 的 split.method / split.ratios",
            "mri-cls prepare；旧包评估被拒",
            "约 10 秒",
        ),
        (
            "关掉一种数据增强",
            "train/*.yaml 的 enabled: false",
            "pytest 增强链测试",
            "约 30 秒",
        ),
    ]
    x0 = LEFT
    y0 = 1_627_632
    header_h = 420_000
    row_h = 620_000
    x = x0
    for index, title in enumerate(header):
        add_rect(slide, x, y0, columns[index], header_h, DARK)
        add_text(
            slide,
            x + 100_000,
            y0,
            columns[index] - 140_000,
            header_h,
            [{"text": title, "size": 11, "bold": True, "color": WHITE}],
            anchor=MSO_ANCHOR.MIDDLE,
        )
        x += columns[index]
    for row_index, values in enumerate(rows):
        y = y0 + header_h + row_index * row_h
        fill = CARD if row_index % 2 == 0 else CARD2
        x = x0
        for col_index, value in enumerate(values):
            add_rect(slide, x, y, columns[col_index], row_h, fill, line=BORDER)
            size = 10.5 if col_index in (1, 2) else 11
            bold = col_index == 0
            add_text(
                slide,
                x + 100_000,
                y,
                columns[col_index] - 140_000,
                row_h,
                [{"text": value, "size": size, "bold": bold, "color": INK}],
                anchor=MSO_ANCHOR.MIDDLE,
            )
            x += columns[col_index]

    add_rect(slide, LEFT, 5_300_000, CONTENT_W, 430_000, CARD2)
    add_text(
        slide,
        758_368,
        5_300_000,
        CONTENT_W - 200_000,
        430_000,
        [
            {
                "text": "纪律：每步只新增文件或改配置；变更后跑质量门；演示前 git switch -c defense-demo，结束后 reset。",
                "size": 11,
                "color": NAVY,
            }
        ],
        anchor=MSO_ANCHOR.MIDDLE,
    )
    so_what(slide, "所以呢  ·  变化只落在新增文件和配置，git diff 里看不到调用方改动。")


def update_outline(slide) -> None:
    for shape in list(slide.shapes):
        if shape.name.startswith(("Rectangle 8", "Rectangle 12", "Rectangle 16", "Rectangle 20")):
            shape._element.getparent().remove(shape._element)
        elif shape.name in {f"TextBox {n}" for n in range(9, 24)}:
            shape._element.getparent().remove(shape._element)

    items = [
        ("01", "场景与边界", "谁用、主指标、更贵的错误、不做什么"),
        ("02", "数据与设计口径", "6,336 张的类别与切分、宏 F1、朴素基线"),
        ("03", "架构与流程", "四层依赖、产物链、快照与模型包契约"),
        ("04", "结果与主指标", "三模型对比、Mild_Demented 召回与混淆矩阵"),
        ("05", "工程质量与现场应变", "一条质量门、9 次破坏实验、5 种现场变更"),
        ("06", "限制与分工", "已知限制、50/50 分工、追问准备"),
    ]
    row_h = 640_000
    gap = 60_000
    for index, (number, title, subtitle) in enumerate(items):
        y = 1_650_000 + index * (row_h + gap)
        add_rect(slide, LEFT, y, CONTENT_W, row_h, CARD if index % 2 == 0 else CARD2)
        add_rect(slide, LEFT, y, 50292, row_h, NAVY)
        add_text(
            slide,
            LEFT + 250_000,
            y + 100_000,
            822_960,
            457_200,
            [{"text": number, "size": 26, "bold": True, "color": NAVY}],
        )
        add_text(
            slide,
            LEFT + 1_262_400,
            y + 60_000,
            3_840_480,
            365_760,
            [{"text": title, "size": 19, "bold": True, "color": DARK}],
        )
        add_text(
            slide,
            LEFT + 1_262_400,
            y + 380_000,
            8_961_120,
            260_000,
            [{"text": subtitle, "size": 13, "color": MUTED}],
        )


def relabel_sections(prs) -> None:
    replacements = {
        "04 · 结果": "04 · 结果与主指标",
        "04 · 工程质量": "05 · 工程质量与现场应变",
        "04 · 限制与分工": "06 · 限制与分工",
    }
    for slide in prs.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text.strip()
            if text in replacements:
                paragraph = shape.text_frame.paragraphs[0]
                paragraph.runs[0].text = replacements[text]


def fix_config_places(prs) -> None:
    for slide in prs.slides:
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            if shape.text_frame.text.strip() == "配置事实分三处":
                shape.text_frame.paragraphs[0].runs[0].text = "配置事实分四份"
                continue
            for paragraph in shape.text_frame.paragraphs:
                if paragraph.text.startswith("dataset.yaml / models.yaml / train/*.yaml"):
                    paragraph.runs[
                        0
                    ].text = "dataset.yaml / models.yaml / train/*.yaml / exclude.yaml。"


def renumber_pages(prs) -> None:
    total = len(prs.slides)
    for index, slide in enumerate(prs.slides):
        page = index + 1
        if page in (1, total):
            continue
        label = f"{page:02d} / {total}"
        boxes = [
            shape
            for shape in slide.shapes
            if shape.has_text_frame and PAGE_RE.match(shape.text_frame.text.strip())
        ]
        for shape in boxes:
            shape.text_frame.paragraphs[0].runs[0].text = label


def reorder(prs, order: list[int]) -> None:
    list_element = prs.slides._sldIdLst
    items = list(list_element)
    for item in items:
        list_element.remove(item)
    for index in order:
        list_element.append(items[index])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prs = Presentation(args.input)
    if len(prs.slides) != 9:
        raise SystemExit(f"预期原始 9 页，实际 {len(prs.slides)} 页；请确认输入文件")

    update_outline(prs.slides[1])
    relabel_sections(prs)
    fix_config_places(prs)

    build_architecture_slide(prs)
    build_metric_slide(prs)
    build_change_slide(prs)

    # target order: cover, outline, scenario, data, arch, arch-diagram, results,
    # metric, quality, change plan, limits, closing
    reorder(prs, [0, 1, 2, 3, 4, 9, 5, 10, 6, 11, 7, 8])
    renumber_pages(prs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(args.output)
    print(f"saved {args.output} ({len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
