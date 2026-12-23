"""Fill the individual report template with this project's real evidence.

Usage:
    py -3.13 scripts/build_report_docx.py --template <template.docx> --output <report.docx>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "report_figures"

BODY_FONT = "宋体"
CODE_FONT = "Consolas"


def set_run_font(run, name: str, size: float, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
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


class Builder:
    def __init__(self, document: Document) -> None:
        self.doc = document
        self.cursor = None
        self.figure_no = 0

    def paragraph(self, text: str) -> None:
        para = self.doc.add_paragraph()
        para.paragraph_format.first_line_indent = Pt(24)
        para.paragraph_format.line_spacing = 1.5
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = para.add_run(text)
        set_run_font(run, BODY_FONT, 12)
        self._move(para)

    def heading2(self, text: str) -> None:
        para = self.doc.add_paragraph(style="Heading 2")
        para.paragraph_format.space_before = Pt(10)
        para.paragraph_format.space_after = Pt(6)
        run = para.add_run(text)
        set_run_font(run, BODY_FONT, 13.5, bold=True)
        self._move(para)

    def code(self, text: str) -> None:
        para = self.doc.add_paragraph()
        para.paragraph_format.first_line_indent = Pt(0)
        para.paragraph_format.line_spacing = 1.05
        para.paragraph_format.space_before = Pt(4)
        para.paragraph_format.space_after = Pt(4)
        run = para.add_run(text)
        set_run_font(run, CODE_FONT, 9.5)
        shade(para)
        self._move(para)

    def figure(self, filename: str, caption: str, number: str) -> None:
        self.figure_no += 1
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(2)
        run = para.add_run()
        run.add_picture(str(FIGURES / filename), width=Cm(15.5))
        self._move(para)

        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(8)
        cap_run = cap.add_run(f"图{number} {caption}")
        set_run_font(cap_run, BODY_FONT, 10.5)
        self._move(cap)

    def _move(self, para) -> None:
        element = para._p
        element.getparent().remove(element)
        self.cursor._p.addnext(element)
        self.cursor = para


def fill_cover(doc: Document) -> None:
    table = doc.tables[0]
    values = {
        1: "软件工程（人工智能）",
        2: "2024级",
        3: "李玺凯",
        4: "基于深度学习的阿尔茨海默病 MRI 图像分类",
    }
    for row_index, value in values.items():
        cell = table.rows[row_index].cells[1]
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(value)
        set_run_font(run, BODY_FONT, 12)

    table = doc.tables[0]
    row = table.add_row()
    table._tbl.remove(row._tr)
    table.rows[3]._tr.addnext(row._tr)
    labels = ("学　　号：", "2428624108")
    for index, value in enumerate(labels):
        cell = row.cells[index]
        cell.text = ""
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if index == 1 else WD_ALIGN_PARAGRAPH.LEFT
        run = para.add_run(value)
        set_run_font(run, BODY_FONT, 12)


def find_paragraph(doc: Document, predicate):
    for para in doc.paragraphs:
        if predicate(para.text.strip()):
            return para
    raise LookupError("模板段落未找到")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    doc = Document(args.template)

    # Remove the template's placeholder screenshot paragraph (image without text).
    for para in list(doc.paragraphs):
        if para._p.findall(".//" + qn("a:blip")) and not para.text.strip():
            para._p.getparent().remove(para._p)

    # Tighten the cover so the six-row table stays on one page.
    removed = 0
    for para in list(doc.paragraphs):
        if para.text.strip() == "个人项目报告":
            para.paragraph_format.space_before = Pt(24)
            break
        if not para.text.strip() and removed < 2:
            para._p.getparent().remove(para._p)
            removed += 1

    fill_cover(doc)

    overview_anchor = find_paragraph(doc, lambda t: t.startswith("说明项目目的"))
    environment_anchor = find_paragraph(doc, lambda t: t == "软、硬件环境")
    implement_anchor = find_paragraph(doc, lambda t: t.startswith("以个人主要负责内容为主"))
    caption_anchor = find_paragraph(doc, lambda t: t == "图2-1 用户页面图")
    reflection_anchor = find_paragraph(doc, lambda t: t.startswith("详细写开发过程"))

    for placeholder in (
        overview_anchor,
        environment_anchor,
        implement_anchor,
        caption_anchor,
        reflection_anchor,
    ):
        placeholder._p.getparent().remove(placeholder._p)

    doc.core_properties.author = "李玺凯"
    doc.core_properties.title = "个人项目报告：基于深度学习的阿尔茨海默病 MRI 图像分类"

    builder = Builder(doc)

    # ---------- 1.1 项目概述 ----------
    builder.cursor = find_paragraph(doc, lambda t: t == "1.1 项目概述")
    builder.paragraph(
        "阿尔茨海默病（Alzheimer's Disease, AD）是一种不可逆的神经退行性疾病，"
        "早期阶段在 MRI 上表现为脑室扩大、海马体积缩小等细微结构变化，肉眼阅片"
        "一致性有限。把深度学习用于 MRI 切片分类，可以帮助研究与教学场景快速筛查"
        "可疑样本；但它不能替代临床诊断，这也是本项目所有文档反复强调的边界。"
    )
    builder.paragraph(
        "本项目的目标不是追求单次最高准确率，而是把“数据准备 → 训练 → 模型包 → "
        "评估 → 推理”做成一条有契约、可复现、可追溯、可扩展的流水线：换数据集只改"
        "配置，加模型、加检查只新增文件，训练、评估、推理之间通过自包含模型包解耦。"
        "数据为 Kaggle 公开的 Alzheimer Brain MRI（CC0），共 6,336 张 128×128 灰度"
        "MRI 切片，三个类别 Non_Demented、Very_Mild_Demented、Mild_Demented，"
        "官方划分为 4,435 / 950 / 951。类别明显不均衡，所以主指标定为宏 F1，并重点"
        "关注 Mild_Demented 的召回率。"
    )
    builder.paragraph(
        "小组共两人：组长胡浩然负责问题定义与架构、模型与训练、模型包与评估，以及"
        "训练配置、命令注册、解耦等扩展；本人（李玺凯，组员）负责仓库骨架与分层、"
        "配置与校验、数据流水线与快照、推理入口、测试与质量门，并认领数据侧分层、"
        "运行记录、单次扫描和架构测试四个扩展项。本文只写本人负责的部分，模型效果等"
        "整组结果仅作为上下文引用。"
    )
    builder.paragraph(
        "参考资料：课程《图像分类工程化项目任务书》；Kaggle 数据集 "
        "“Alzheimer Brain MRI”（mohiburrahmanrifat/alzheimer）；项目内的 "
        "docs/design.md、docs/architecture.md 与 docs/adr/；PyTorch 2.14、"
        "torchvision 0.29、pytest 9 与 ruff 0.17 的官方文档。"
    )

    # ---------- 1.2 运行环境 ----------
    builder.cursor = find_paragraph(doc, lambda t: t == "1.2 运行环境")
    builder.paragraph(
        "硬件：x86_64 笔记本，NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存），"
        "训练三个模型时使用 CUDA 加速；数据规模较小，CPU 也能完成推理与测试。"
    )
    builder.paragraph(
        "软件：Windows 11 + PowerShell；Git 2.55；Python 3.13.5。按课程与本次作业"
        "要求，不使用 uv 创建虚拟环境，直接使用本机全局 Python 3.13.5，依赖通过"
        "requirements.lock 精确锁定（torch 2.14.0+cu132、torchvision 0.29.2+cu132、"
        "numpy 2.5.3、scikit-learn 1.9.1、matplotlib 3.11.2、PyYAML 6.0.3、"
        "Pillow 11.3.0、pytest 9.1.1、ruff 0.17.7）。"
    )
    builder.paragraph(
        "安装与自检：执行 py -3.13 scripts/install_env.py 完成依赖与可编辑安装，"
        "随后用 mri-cls 统一入口调用各子命令；质量门为 py -3.13 "
        "scripts/quality_gate.py。"
    )
    builder.figure("fig-env.jpg", "版本信息与统一命令行入口（mri-cls --help）", "1-1")

    # ---------- 2 实现方案 ----------
    builder.cursor = find_paragraph(doc, lambda t: t == "2 实现方案")
    builder.paragraph(
        "实现按“入口层 → 流程层 → 能力层 → 基础层”自下而上组织，依赖只允许向下。"
        "本人负责的模块集中在能力层与基础层：仓库骨架（M2）、配置与校验（M3）、"
        "数据流水线（M4）、推理入口（M7）、测试与质量门（M8），以及扩展项 X1"
        "（数据侧按职责分层）、X5（运行记录、日志与计时）、X9（检查只读一次数据）、"
        "X22（架构测试）。报告中的终端图均由实际命令运行输出生成，命令、时间与结果"
        "未手工改写。"
    )
    builder.heading2("2.1 总体思路与职责边界")
    builder.paragraph(
        "我把“会变的东西”全部放进配置，“会重复的逻辑”收敛到唯一实现：类别表、"
        "路径、划分方式、检查项写在 dataset.yaml；模型启用与输入通道写在 "
        "models.yaml；训练超参与增强写在 configs/train/*.yaml。代码只负责机制，"
        "因此加一个检查、换一种布局、改一种划分都不需要动调用方。"
    )
    builder.paragraph(
        "数据侧拆成七个互相独立的子包：layouts（目录与文件名组织形式）、checks"
        "（一项检查一个目录）、splits（source/random/stratified）、snapshot"
        "（单次扫描与内容指纹）、stats（只用训练集算均值方差）、config（严格配置）、"
        "pipeline（串起整条流水线）。跨子包只允许导入包级公开接口，这条规则由架构"
        "测试守着。"
    )
    builder.figure(
        "fig-catalog.jpg",
        "catalog 子命令列出全部已注册的布局、检查、划分、增强与模型",
        "2-1",
    )

    builder.heading2("2.2 仓库骨架与统一入口（M2）")
    builder.paragraph(
        "工程采用 src 布局的可安装包，pyproject.toml 声明 mri-cls 命令入口，"
        "根目录不堆脚本。所有子命令由注册表自动发现：commands/ 下每个文件在导入时"
        "调用 register_command，cli.py 只负责遍历注册表并生成 argparse 子解析器，"
        "因此新增子命令不需要改入口文件，插件也可以通过 entry point 注册。"
    )
    builder.code(
        "class Command:\n"
        "    name: str\n"
        "    help: str\n"
        "    configure: Callable[[argparse.ArgumentParser], None]\n"
        "    handler: Handler\n\n"
        "for name, command in COMMANDS.items():\n"
        "    subparser = subparsers.add_parser(name, help=command.help)\n"
        "    command.configure(subparser)\n"
        "    subparser.set_defaults(handler=command.handler)"
    )
    builder.paragraph(
        "同时用 .gitignore 排除原始数据、运行产物和缓存；README 给出从安装到 predict "
        "的每条命令和预期输出，老师照 README 即可复现。"
    )

    builder.heading2("2.3 配置与校验（M3）")
    builder.paragraph(
        "配置读取即校验，且错误必须指出位置。严格 YAML 加载器拒绝重复键，并把 "
        "yes/no/on/off 从隐式布尔解析中移除，只认 true/false，避免“写错却悄悄用了"
        "默认值”；schema 层对未知键、类型、枚举、取值范围逐项检查，报错统一为"
        "“文件 › 字段: 原因”，并给出“是不是想写 …？”的建议。未知模型名、已停用模型、"
        "模型不存在的参数，在加载训练配置时就会失败，而不是等到训练中途。"
    )
    builder.code(
        "class ConfigError(ProjectError):\n"
        "    def __init__(self, source, field, reason):\n"
        '        location = f"{source} › {field}" if field else source\n'
        '        super().__init__(f"{location}: {reason}")'
    )
    builder.paragraph(
        "每次运行还会把生效配置与配置指纹写入快照和运行记录，便于事后追溯“这个模型"
        "是用哪份配置训出来的”。"
    )
    builder.figure(
        "fig-config-error.jpg",
        "把 seed 故意写成 seeed，启动即报错并提示正确字段",
        "2-2",
    )

    builder.heading2("2.4 数据流水线与快照（M4、X1、X9）")
    builder.paragraph(
        "prepare 是数据侧唯一入口：按配置选择布局扫描文件，一次读取完成解码、内容"
        "SHA-256、宽高、通道、像素和与平方和，随后做划分、跑检查、按 exclude.yaml "
        "显式剔除、再跑一次检查，最后发布快照。检查项只消费这张元数据表，不重新打开"
        "图片，这既保证了“每张图只读一次”（X9），也让检查逻辑可以脱离文件系统单测。"
    )
    builder.paragraph(
        "目前启用六项检查：可读性、类别已知、内容重复与标签矛盾、类别均衡、划分"
        "覆盖、图像规格。检查只报告不删除：类别表之外的文件保留在审计表中且 label=-1，"
        "由 known_class 报错阻断发布，必须写进 exclude.yaml 并注明原因才能剔除；剔除后"
        "再检查一次，防止剔除破坏“每个划分都覆盖每个类别”。"
    )
    builder.code(
        "data = absolute.read_bytes()\n"
        'row["sha256"] = hashlib.sha256(data).hexdigest()\n'
        "decoded = decode_bytes(data)\n"
        "sums, sumsq, count = pixel_moments(decoded)"
    )
    builder.paragraph(
        "快照指纹由规范化后的整表计算：路径、类别、label、source_split、split 与文件"
        "内容 SHA-256 共同决定。任何一张图被替换、任何一个标签或划分被改动，指纹都会"
        "变化，模型包与新快照无法对上，评估会直接拒绝出数字。归一化用的均值和标准差"
        "只用训练集计算，并随快照保存。"
    )
    builder.code(
        "canonical_rows.append({\n"
        '    "path": path, "class_name": row["class_name"],\n'
        '    "label": row["label"], "split": row["split"],\n'
        '    "sha256": files[path]["sha256"],\n'
        "})\n"
        "return sha256_text(canonical_json(canonical_rows))"
    )
    builder.figure(
        "fig-prepare.jpg",
        "prepare 一条命令完成扫描、检查、划分并发布快照（当前指纹 ca29358710f80652）",
        "2-3",
    )

    builder.heading2("2.5 推理入口（M7）")
    builder.paragraph(
        "predict 支持单张图片和文件夹两种输入。预处理方案与类别表都从模型包读取，"
        "推理代码里不重写均值和尺寸；批量推理按 batch 组装，输出 predictions.csv，"
        "列为 path、status、predicted_class、probability、true_class、error。坏图、"
        "三通道图、尺寸不符的图不会被静默跳过，而是逐张写出 status=error 与具体原因；"
        "如果目录中的图片能在模型包对应的快照里按内容哈希找到，会顺带给出真实类别，"
        "方便人工核对。"
    )
    builder.code(
        "except (InputValidationError, OSError) as exc:\n"
        "    error_rows.append({\n"
        '        "path": display, "status": "error",\n'
        '        "predicted_class": "", "error": str(exc),\n'
        "    })"
    )
    builder.figure(
        "fig-predict.jpg",
        "对 test/Mild_Demented 文件夹推理：135 张全部有效，输出前五行",
        "2-4",
    )

    builder.heading2("2.6 运行记录与统一计时（X5）")
    builder.paragraph(
        "每个命令都在 runs/<阶段>/<数据集>/<时间>-<模型>/ 下创建独立目录，互不覆盖，"
        "目录中有 run.yaml 和 run.log。run.yaml 记录命令、Git 提交与是否有未提交改动、"
        "配置指纹、快照指纹、开始与结束时间、退出码、耗时；未捕获异常会写入日志并回填"
        "到 run.yaml 的 error 与 status=failed，失败运行也能追溯。全项目只有 common/"
        "timing.py 可以读时钟，检查项、每轮训练、评估与推理的耗时都进入对应报告。"
    )
    builder.code(
        'with run_session(project_root, stage="prepare", dataset=config.name) as session:\n'
        "    result = prepare_dataset(config, project_root, run_id=session.path.name)\n"
        "    session.add(snapshot_fingerprint=result.fingerprint, total=result.total)"
    )

    builder.heading2("2.7 测试、架构测试与质量门（M8、X22）")
    builder.paragraph(
        "测试分三层：tests/unit 覆盖配置、布局、检查、划分、快照、模型包、推理、运行"
        "记录与对比；tests/architecture 用 AST 检查依赖方向与项目规矩；tests/e2e 在"
        "临时目录里现造 16×16 小图，跑通 prepare → 训练 1 轮 → evaluate → predict，"
        "不依赖真实数据和 GPU。质量门是一条命令，串起 ruff lint、ruff format 检查与 "
        "pytest，全绿才算完成；当前共 58 个测试。"
    )
    builder.paragraph(
        "架构测试把口头约定变成红灯规则：依赖只能向下、评估与推理不得导入训练包、"
        "common 不得依赖业务包、库代码禁止 print、只有 timing 模块可以读时钟、只有 "
        "common/images.py 可以导入 Pillow、检查实现不得导入文件或图像库、训练与推理"
        "代码不得出现具体模型名分支、跨数据子包必须走公开接口。每一条都做过“改坏它、"
        "看它变红”的破坏实验，9 份日志保存在 docs/evidence/。"
    )
    builder.code(
        "def test_evaluation_and_inference_do_not_import_training() -> None:\n"
        '    for layer in ("evaluate", "infer"):\n'
        "        for path in _python_files(PACKAGE / layer):\n"
        "            assert not any(\n"
        '                _layer_of(m) == "train" for m in _imported_modules(path)\n'
        "            )"
    )
    builder.figure(
        "fig-quality-gate.jpg",
        "一条命令跑完 lint、格式检查与 58 个测试，输出 ALL GREEN",
        "2-5",
    )
    builder.figure(
        "fig-architecture-tests.jpg",
        "9 条架构测试全部通过，依赖方向与项目规矩被守住",
        "2-6",
    )

    builder.heading2("2.8 实现结果")
    builder.paragraph(
        "数据侧：规范数据 6,336 张全部通过检查，发布快照 "
        "ca29358710f80652511c840a6a476b005316918db33b813b00ec7d31cf0ec725，"
        "train/val/test 为 4,435/950/951，三类别为 3,200/2,240/896，检查报告 0 error、"
        "0 warning。工程侧：58 个测试通过，9 条架构规则可被破坏实验验证，质量门一条"
        "命令全绿。推理侧：对 test/Mild_Demented 的 135 张图片批量推理，全部有效、"
        "0 张因输入问题失败，输出 CSV 含预测类别、置信度与真实类别。"
    )
    builder.paragraph(
        "整组训练结果作为上下文：在相同快照、相同 test 上，ResNet-18 的宏 F1 为 "
        "0.986658、准确率 0.987382；MobileNetV3-Small 为 0.911002 / 0.910620；从零"
        "训练的小 CNN 为 0.474836 / 0.560463；多数类基线宏 F1 仅 0.223620。这些数字"
        "由 evaluate 与 compare 命令生成，报告在 reports/alzheimer_mri/，我没有手工"
        "改写。"
    )

    # ---------- 3 心得体会 ----------
    builder.cursor = find_paragraph(doc, lambda t: t == "3 项目经验及心得体会")
    builder.paragraph(
        "这次项目让我最深的体会是：工程化的难点不在写出一个能跑通的脚本，而在让"
        "“换数据、加模型、加检查”这些迟早会发生的变化只落在一处。刚开始我也习惯把"
        "类别名、路径、均值方差直接写在训练代码里，结果第一次接新数据就要改四五处，"
        "改完还担心漏了哪一处。把事实收敛到 YAML、把校验提前到启动时之后，错误从"
        "“训练三轮才发现标签对不上”变成“启动一秒就报出文件和字段”，返工成本完全"
        "不是一个量级。"
    )
    builder.paragraph(
        "第二个体会是“检查只读一次”这种看似琐碎的优化，其实决定了代码能不能被测试。"
        "最初检查器各自打开图片，既慢又必须在测试里准备真实数据；改成一次扫描生成"
        "元数据表、检查只消费表之后，单个检查可以喂几行字典就测，端到端也能用 "
        "16×16 的小图跑。把副作用收敛到一个入口，测试才真正变得便宜。"
    )
    builder.paragraph(
        "第三个体会来自写架构测试和破坏实验。规则写在文档里没人会看，写在测试里"
        "才会在提交前拦住人。我故意让评估去 import 训练包、让检查去 print、让业务"
        "代码直接调 time.perf_counter，看着对应测试一条条变红，才确认这些规矩不是"
        "摆设。同样，模型包记录快照指纹后，我第一次体验到“数据对不上就拒绝出数字”"
        "比“打条警告继续算”让人安心得多。"
    )
    builder.paragraph(
        "不足也很清楚：数据没有病人编号，无法做病人级划分，这是我们写进限制而不是"
        "回避的问题；两人小组的分支评审和互评还没有真正跑起来，团队协作分仍有缺口；"
        "推理耗时在不同负载下波动明显，只能作为参考。下一步我打算先把组内的 PR 评审"
        "补起来，再尝试把检查项并行化，验证 X9 第二档的大数据量场景。"
    )
    builder.paragraph(
        "总的来说，这次实训让我从“会调库”转向“会设计边界”：先想清楚谁是事实的"
        "唯一来源、谁只能依赖谁、失败时应该在哪一层报错，再去写代码。这个习惯比任何"
        "一个模型分数都更有迁移价值。"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
