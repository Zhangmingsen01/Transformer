from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt
except ImportError as exc:  # pragma: no cover - exercised only on missing deps.
    raise SystemExit(
        "Missing Word dependency. Install it with: "
        "python -m pip install python-docx python-pptx"
    ) from exc

try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor as PptRGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches as PptInches
    from pptx.util import Pt as PptPt
except ImportError as exc:  # pragma: no cover - exercised only on missing deps.
    raise SystemExit(
        "Missing PowerPoint dependency. Install it with: "
        "python -m pip install python-docx python-pptx"
    ) from exc


WORD_OUTPUT = "实验4_基于Transformer的神经机器翻译实验报告.docx"
PPT_OUTPUT = "实验4_基于Transformer的神经机器翻译汇报.pptx"
DEFAULT_FONT = "SimSun"
PPT_FONT = "Microsoft YaHei"

COVER_LINES = [
    "姓名：________",
    "学号：________",
    "班级：________",
    "课程：深度学习",
    "实验名称：实验4 基于Transformer的神经机器翻译",
    "日期：2026年5月24日",
]

PRINCIPLE_SECTION = [
    "## 实验原理",
    "",
    "神经机器翻译可以看作条件序列生成任务：模型在给定源语言句子的条件下，自回归地预测目标语言序列。Transformer 使用自注意力机制直接建模序列中任意两个位置之间的依赖关系，相比循环神经网络更容易并行训练，也更适合处理长距离依赖。",
    "",
    "本实验采用标准 encoder-decoder Transformer。编码器将源句词嵌入与正弦位置编码相加后，经过多层多头自注意力和前馈网络得到源语言上下文表示；解码器在训练阶段接收右移后的目标序列，并通过 masked self-attention、encoder-decoder attention 和前馈网络预测下一个目标词。",
    "",
    "训练目标为最小化目标序列的交叉熵损失，并在 baseline 中加入标签平滑以缓解模型过度自信。推理阶段使用 beam search 保留多个候选翻译，再结合长度惩罚选择最终输出。本实验最终使用 BLEU4 评价模型输出与参考译文之间的 n-gram 匹配程度。",
    "",
]

FIGURES = [
    ("report_figures_strategy_node13/fig1_zh2en_strategy_dev_bleu_curve.png", "图1 zh2en 三种训练策略验证集 BLEU 曲线"),
    ("report_figures_strategy_node13/fig2_zh2en_strategy_test_bleu_bar.png", "图2 zh2en 三种训练策略测试集 BLEU 对比"),
    ("report_figures_strategy_node13/fig3_zh2en_strategy_epoch_time_bar.png", "图3 zh2en 三种训练策略平均单轮耗时对比"),
    ("report_figures_strategy_node13/fig4_en2zh_strategy_dev_bleu_curve.png", "图4 en2zh 三种训练策略验证集 BLEU 曲线"),
    ("report_figures_strategy_node13/fig5_en2zh_strategy_test_bleu_bar.png", "图5 en2zh 三种训练策略测试集 BLEU 对比"),
    ("report_figures_strategy_node13/fig6_en2zh_strategy_epoch_time_bar.png", "图6 en2zh 三种训练策略平均单轮耗时对比"),
    ("report_figures_ablation_node12/fig7_ablation_bleu_curve.png", "图7 zh2en 模型容量消融验证集 BLEU 曲线"),
    ("report_figures_ablation_node12/fig8_ablation_best_bleu_bar.png", "图8 zh2en 模型容量消融最佳 BLEU 对比"),
    ("report_figures_ablation_node12/fig9_ablation_epoch_time_bar.png", "图9 zh2en 模型容量消融平均单轮耗时对比"),
    ("report_figures_en2zh_ablation_node12/fig10_en2zh_ablation_bleu_curve.png", "图10 en2zh 模型容量消融验证集 BLEU 曲线"),
    ("report_figures_en2zh_ablation_node12/fig11_en2zh_ablation_best_bleu_bar.png", "图11 en2zh 模型容量消融最佳 BLEU 对比"),
    ("report_figures_en2zh_ablation_node12/fig12_en2zh_ablation_epoch_time_bar.png", "图12 en2zh 模型容量消融平均单轮耗时对比"),
]

STRATEGY_LABELS = {
    "baseline": "baseline",
    "no_ls": "no-LS",
    "warmup2000": "warmup=2000",
}

CATEGORY_LABELS = {
    "good": "较好样例",
    "repetitive": "重复样例",
    "awkward_or_undertranslated": "欠佳样例",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Word and PPT reports for the Transformer experiment.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root containing docs and output figures.",
    )
    return parser.parse_args()


def clean_inline_markdown(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", r"\2", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = text.replace("**", "")
    return text.strip()


def figure_key_from_markdown(line: str) -> str | None:
    match = re.search(r"!\[[^\]]*\]\(([^)]+)\)", line)
    if not match:
        return None
    return match.group(1).strip()


def normalize_strategy(raw: str) -> str:
    key = raw.strip().lower().replace("-", "_")
    aliases = {
        "baseline": "baseline",
        "no_ls": "no_ls",
        "nols": "no_ls",
        "warmup2000": "warmup2000",
        "warmup_2000": "warmup2000",
    }
    return aliases.get(key, key)


def validate_inputs(project_root: Path) -> tuple[Path, Path, Path, Path, dict[str, Path]]:
    docs_dir = project_root / "docs"
    draft_path = docs_dir / "实验报告.md"
    strategy_dir = docs_dir / "report_figures_strategy_node13"
    summary_path = strategy_dir / "strategy_summary.csv"
    case_path = strategy_dir / "strategy_case_examples.json"
    figure_paths = {key: docs_dir / key for key, _ in FIGURES}

    required_paths = [draft_path, summary_path, case_path, *figure_paths.values()]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Required report inputs are missing:\n{formatted}")

    return draft_path, summary_path, case_path, docs_dir, figure_paths


def read_strategy_summary(summary_path: Path) -> list[dict[str, str]]:
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 6:
        raise ValueError(f"Expected 6 strategy rows, got {len(rows)} in {summary_path}")
    return rows


def read_case_examples(case_path: Path) -> list[dict[str, str]]:
    with case_path.open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Case example file is empty or invalid: {case_path}")
    return cases


def set_run_font(run, font_name: str = DEFAULT_FONT, size: Pt | None = None, bold: bool | None = None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = size
    if bold is not None:
        run.bold = bold


def set_paragraph_font(paragraph, font_name: str = DEFAULT_FONT, size: Pt | None = None) -> None:
    for run in paragraph.runs:
        set_run_font(run, font_name=font_name, size=size)


def configure_document_styles(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)

    normal = document.styles["Normal"]
    normal.font.name = DEFAULT_FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), DEFAULT_FONT)
    normal.font.size = Pt(10.5)

    for style_name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12), ("Heading 4", 11)]:
        style = document.styles[style_name]
        style.font.name = DEFAULT_FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), DEFAULT_FONT)
        style.font.size = Pt(size)
        style.font.bold = True


def add_cover(document: Document) -> None:
    for _ in range(3):
        document.add_paragraph()

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("实验4：基于Transformer的神经机器翻译实验报告")
    set_run_font(title_run, size=Pt(22), bold=True)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("基于 PyTorch 的中英双向翻译策略对比实验")
    set_run_font(subtitle_run, size=Pt(14))

    for _ in range(4):
        document.add_paragraph()

    for line in COVER_LINES:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(line)
        set_run_font(run, size=Pt(14))

    document.add_page_break()


def add_page_footer(document: Document) -> None:
    footer = document.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("实验4 基于Transformer的神经机器翻译")
    set_run_font(run, size=Pt(9))


def add_markdown_heading(document: Document, line: str) -> None:
    level = len(line) - len(line.lstrip("#"))
    title = clean_inline_markdown(line[level:].strip())
    document.add_heading(title, level=min(max(level, 1), 4))


def add_body_paragraph(document: Document, text: str, indent: bool = True) -> None:
    paragraph = document.add_paragraph(clean_inline_markdown(text))
    paragraph.paragraph_format.line_spacing = 1.25
    if indent:
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
    set_paragraph_font(paragraph, size=Pt(10.5))


def add_bullet_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.add_run(clean_inline_markdown(text.lstrip("-").strip()))
    paragraph.paragraph_format.line_spacing = 1.2
    set_paragraph_font(paragraph, size=Pt(10.5))


def add_strategy_table(document: Document, summary_rows: list[dict[str, str]]) -> None:
    headers = ["Direction", "Strategy", "Best Epoch", "Best Dev BLEU", "Test BLEU", "Avg Epoch Time (s)"]
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = header
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                set_run_font(run, size=Pt(9), bold=True)

    for row in summary_rows:
        strategy_key = normalize_strategy(row["strategy"])
        values = [
            row["direction"],
            STRATEGY_LABELS.get(strategy_key, row["strategy"]),
            row["best_epoch"],
            f"{float(row['best_dev_bleu']):.2f}",
            f"{float(row['test_bleu']):.2f}",
            f"{float(row['avg_epoch_seconds']):.1f}",
        ]
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = value
            for paragraph in cells[index].paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=Pt(9))
    document.add_paragraph()


def add_figure(document: Document, image_path: Path, caption: str, width_inches: float = 5.85) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))

    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_run = caption_paragraph.add_run(caption)
    set_run_font(caption_run, size=Pt(9))


def preprocess_markdown(lines: Iterable[str]) -> list[str]:
    output: list[str] = []
    inserted_principle = False
    for line in lines:
        stripped = line.strip()
        if not inserted_principle and stripped.startswith("## 2."):
            output.extend(PRINCIPLE_SECTION)
            inserted_principle = True
        output.append(line)
    if not inserted_principle:
        output.extend(PRINCIPLE_SECTION)
    return output


def add_markdown_body(
    document: Document,
    draft_path: Path,
    summary_rows: list[dict[str, str]],
    figure_paths: dict[str, Path],
) -> None:
    raw_lines = draft_path.read_text(encoding="utf-8").splitlines()
    lines = preprocess_markdown(raw_lines)
    figure_captions = dict(FIGURES)
    paragraph_parts: list[str] = []
    table_lines: list[str] = []
    inserted_summary_table = False
    inserted_figures: set[str] = set()

    def flush_paragraph() -> None:
        nonlocal paragraph_parts
        if not paragraph_parts:
            return
        add_body_paragraph(document, " ".join(part.strip() for part in paragraph_parts))
        paragraph_parts = []

    def flush_table() -> None:
        nonlocal table_lines, inserted_summary_table
        if not table_lines:
            return
        if not inserted_summary_table:
            add_strategy_table(document, summary_rows)
            inserted_summary_table = True
        table_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            flush_table()
            continue

        figure_key = figure_key_from_markdown(stripped)
        if figure_key:
            flush_paragraph()
            flush_table()
            add_figure(document, figure_paths[figure_key], figure_captions[figure_key])
            inserted_figures.add(figure_key)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            table_lines.append(stripped)
            continue

        if stripped.startswith("#"):
            flush_paragraph()
            flush_table()
            add_markdown_heading(document, stripped)
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            flush_table()
            add_bullet_paragraph(document, stripped)
            continue

        paragraph_parts.append(stripped)

    flush_paragraph()
    flush_table()

    missing_figures = [key for key, _ in FIGURES if key not in inserted_figures]
    if missing_figures:
        document.add_heading("补充图表", level=2)
        for key in missing_figures:
            add_figure(document, figure_paths[key], figure_captions[key])


def generate_word_report(output_path: Path, draft_path: Path, summary_rows: list[dict[str, str]], figure_paths: dict[str, Path]) -> None:
    document = Document()
    configure_document_styles(document)
    add_cover(document)
    add_page_footer(document)
    add_markdown_body(document, draft_path, summary_rows, figure_paths)
    document.save(output_path)


def add_ppt_textbox(slide, left, top, width, height, text, font_size=18, bold=False, color=(28, 36, 46)):
    shape = slide.shapes.add_textbox(left, top, width, height)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    for run in paragraph.runs:
        run.font.name = PPT_FONT
        run.font.size = PptPt(font_size)
        run.font.bold = bold
        run.font.color.rgb = PptRGBColor(*color)
    return shape


def add_ppt_bullets(slide, left, top, width, height, bullets: list[str], font_size=18) -> None:
    shape = slide.shapes.add_textbox(left, top, width, height)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, bullet in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.space_after = PptPt(8)
        for run in paragraph.runs:
            run.font.name = PPT_FONT
            run.font.size = PptPt(font_size)
            run.font.color.rgb = PptRGBColor(38, 48, 60)


def set_slide_title(slide, title: str) -> None:
    add_ppt_textbox(slide, PptInches(0.55), PptInches(0.22), PptInches(12.2), PptInches(0.55), title, 24, True)


def add_metric_badge(slide, left, top, label: str, value: str, width=1.85) -> None:
    shape = slide.shapes.add_shape(1, left, top, PptInches(width), PptInches(0.78))
    shape.fill.solid()
    shape.fill.fore_color.rgb = PptRGBColor(232, 241, 247)
    shape.line.color.rgb = PptRGBColor(104, 135, 158)
    frame = shape.text_frame
    frame.clear()
    label_p = frame.paragraphs[0]
    label_p.text = label
    value_p = frame.add_paragraph()
    value_p.text = value
    for paragraph, size, bold in [(label_p, 9, False), (value_p, 18, True)]:
        paragraph.alignment = PP_ALIGN.CENTER
        for run in paragraph.runs:
            run.font.name = PPT_FONT
            run.font.size = PptPt(size)
            run.font.bold = bold
            run.font.color.rgb = PptRGBColor(25, 54, 74)


def add_ppt_picture(slide, image_path: Path, left, top, width=None, height=None):
    if width is not None:
        return slide.shapes.add_picture(str(image_path), left, top, width=width)
    if height is not None:
        return slide.shapes.add_picture(str(image_path), left, top, height=height)
    return slide.shapes.add_picture(str(image_path), left, top)


def strategy_rows_by_direction(summary_rows: list[dict[str, str]], direction: str) -> list[dict[str, str]]:
    return [row for row in summary_rows if row["direction"] == direction]


def baseline_row(summary_rows: list[dict[str, str]], direction: str) -> dict[str, str]:
    for row in summary_rows:
        if row["direction"] == direction and normalize_strategy(row["strategy"]) == "baseline":
            return row
    raise ValueError(f"Missing baseline row for {direction}")


def add_strategy_result_table(slide, summary_rows: list[dict[str, str]], left, top, width, height) -> None:
    rows = len(summary_rows) + 1
    cols = 5
    table = slide.shapes.add_table(rows, cols, left, top, width, height).table
    headers = ["方向", "策略", "Best Epoch", "Dev BLEU", "Test BLEU"]
    for column, header in enumerate(headers):
        table.cell(0, column).text = header
    for row_index, row in enumerate(summary_rows, start=1):
        strategy_key = normalize_strategy(row["strategy"])
        values = [
            row["direction"],
            STRATEGY_LABELS.get(strategy_key, row["strategy"]),
            row["best_epoch"],
            f"{float(row['best_dev_bleu']):.2f}",
            f"{float(row['test_bleu']):.2f}",
        ]
        for column, value in enumerate(values):
            table.cell(row_index, column).text = value

    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.CENTER
                for run in paragraph.runs:
                    run.font.name = PPT_FONT
                    run.font.size = PptPt(8.5)
                    run.font.color.rgb = PptRGBColor(28, 36, 46)


def short_case_text(case_items: list[dict[str, str]], direction: str, category: str) -> str:
    for item in case_items:
        if item.get("direction") == direction and item.get("category") == category:
            source = item.get("src_display", "")
            prediction = item.get("prediction_display", "")
            return f"{CATEGORY_LABELS[category]}：{source}\n输出：{prediction}"
    return ""


def generate_ppt_report(
    output_path: Path,
    summary_rows: list[dict[str, str]],
    case_items: list[dict[str, str]],
    figure_paths: dict[str, Path],
) -> None:
    zh_base = baseline_row(summary_rows, "zh2en")
    en_base = baseline_row(summary_rows, "en2zh")

    presentation = Presentation()
    presentation.slide_width = PptInches(13.333)
    presentation.slide_height = PptInches(7.5)
    blank = presentation.slide_layouts[6]

    slide = presentation.slides.add_slide(blank)
    add_ppt_textbox(slide, PptInches(0.75), PptInches(1.55), PptInches(12), PptInches(0.8), "实验4：基于Transformer的神经机器翻译", 34, True)
    add_ppt_textbox(slide, PptInches(0.78), PptInches(2.45), PptInches(11.8), PptInches(0.55), "中英双向翻译、训练策略对比与 BLEU4 评估", 20)
    add_ppt_bullets(slide, PptInches(0.82), PptInches(4.0), PptInches(6.2), PptInches(1.8), COVER_LINES, 15)

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "任务目标与数据集")
    add_ppt_bullets(
        slide,
        PptInches(0.75),
        PptInches(1.05),
        PptInches(5.85),
        PptInches(5.8),
        [
            "任务：基于 Transformer 完成中英双向机器翻译",
            "要求：zh2en 官方测试集 BLEU4 达到或接近 14 以上",
            "数据：NiuTrans.SMT sample-data，约 199630 条平行语料",
            "zh2en：使用官方 dev/test 与 reference",
            "en2zh：固定随机种子 42 自建 1000 条 dev 与 1000 条 test",
        ],
        19,
    )
    add_metric_badge(slide, PptInches(7.05), PptInches(1.3), "训练节点", "node13")
    add_metric_badge(slide, PptInches(9.2), PptInches(1.3), "GPU", "RTX 4090")
    add_metric_badge(slide, PptInches(7.05), PptInches(2.45), "评价指标", "BLEU4")
    add_metric_badge(slide, PptInches(9.2), PptInches(2.45), "最大长度", "80")

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "模型结构与训练配置")
    add_ppt_bullets(
        slide,
        PptInches(0.75),
        PptInches(1.0),
        PptInches(6.2),
        PptInches(5.9),
        [
            "结构：标准 encoder-decoder Transformer",
            "参数：d_model=256，nhead=8，encoder/decoder 均为 4 层",
            "前馈层：dim_feedforward=1024，dropout=0.1",
            "位置编码：正弦位置编码",
            "优化：Adam + Noam scheduler，梯度裁剪 1.0",
            "解码：beam_size=4，length_penalty=0.6",
        ],
        18,
    )
    add_ppt_bullets(
        slide,
        PptInches(7.15),
        PptInches(1.15),
        PptInches(5.4),
        PptInches(4.7),
        [
            "baseline：warmup=4000，label_smoothing=0.1",
            "no-LS：仅关闭 label smoothing",
            "warmup=2000：仅缩短 warmup",
            "zh2en batch size=128",
            "en2zh batch size=64",
        ],
        18,
    )

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "总体实验结果")
    add_strategy_result_table(slide, summary_rows, PptInches(0.6), PptInches(1.0), PptInches(7.1), PptInches(4.15))
    add_metric_badge(slide, PptInches(8.25), PptInches(1.2), "zh2en 最佳", f"{float(zh_base['test_bleu']):.2f}", 2.0)
    add_metric_badge(slide, PptInches(10.55), PptInches(1.2), "en2zh 最佳", f"{float(en_base['test_bleu']):.2f}", 2.0)
    add_ppt_bullets(
        slide,
        PptInches(8.1),
        PptInches(2.55),
        PptInches(4.65),
        PptInches(3.3),
        [
            "两个方向的最佳 test BLEU 均由 baseline 取得",
            "zh2en baseline 达到 14.80，满足课程要求附近水平",
            "no-LS 比 baseline 低约 0.10 BLEU",
            "warmup=2000 前期收敛快，但最终泛化更弱",
        ],
        16,
    )

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "zh2en 策略对比")
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig1_zh2en_strategy_dev_bleu_curve.png"], PptInches(0.6), PptInches(0.95), width=PptInches(5.9))
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig2_zh2en_strategy_test_bleu_bar.png"], PptInches(6.8), PptInches(0.95), width=PptInches(5.8))
    add_ppt_textbox(slide, PptInches(0.8), PptInches(6.55), PptInches(11.7), PptInches(0.45), "baseline test BLEU=14.80；warmup=2000 dev BLEU 更高但 test BLEU 降至 14.39，说明更快收敛不等于更好泛化。", 14)

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "en2zh 策略对比")
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig4_en2zh_strategy_dev_bleu_curve.png"], PptInches(0.6), PptInches(0.95), width=PptInches(5.9))
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig5_en2zh_strategy_test_bleu_bar.png"], PptInches(6.8), PptInches(0.95), width=PptInches(5.8))
    add_ppt_textbox(slide, PptInches(0.8), PptInches(6.55), PptInches(11.7), PptInches(0.45), "en2zh baseline test BLEU=13.68；缩短 warmup 后下降到 12.90，英译中方向对 warmup 设置更敏感。", 14)

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "训练耗时对比")
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig3_zh2en_strategy_epoch_time_bar.png"], PptInches(0.7), PptInches(1.0), width=PptInches(5.75))
    add_ppt_picture(slide, figure_paths["report_figures_strategy_node13/fig6_en2zh_strategy_epoch_time_bar.png"], PptInches(6.9), PptInches(1.0), width=PptInches(5.75))
    add_ppt_textbox(slide, PptInches(0.85), PptInches(6.55), PptInches(11.65), PptInches(0.45), "zh2en 单轮约 422-440 秒；en2zh 单轮约 780-817 秒，整体训练成本明显更高。", 14)

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "翻译样例与误差")
    add_ppt_bullets(
        slide,
        PptInches(0.75),
        PptInches(1.0),
        PptInches(5.9),
        PptInches(5.9),
        [
            short_case_text(case_items, "zh2en", "good"),
            short_case_text(case_items, "zh2en", "repetitive"),
            "zh2en 长句中容易出现结构错乱、重复和语义漂移",
        ],
        14,
    )
    add_ppt_bullets(
        slide,
        PptInches(7.0),
        PptInches(1.0),
        PptInches(5.75),
        PptInches(5.9),
        [
            short_case_text(case_items, "en2zh", "good"),
            short_case_text(case_items, "en2zh", "awkward_or_undertranslated"),
            "en2zh 对实体、长句和中文自然表达更敏感",
        ],
        14,
    )

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "附录：模型容量消融")
    add_ppt_picture(slide, figure_paths["report_figures_ablation_node12/fig8_ablation_best_bleu_bar.png"], PptInches(0.65), PptInches(1.05), width=PptInches(5.75))
    add_ppt_picture(slide, figure_paths["report_figures_en2zh_ablation_node12/fig11_en2zh_ablation_best_bleu_bar.png"], PptInches(6.9), PptInches(1.05), width=PptInches(5.75))
    add_ppt_textbox(slide, PptInches(0.8), PptInches(6.55), PptInches(11.65), PptInches(0.45), "小模型训练更快但 BLEU 上限较低；大模型效果有所提升，但训练成本也明显增加。", 14)

    slide = presentation.slides.add_slide(blank)
    set_slide_title(slide, "总结")
    add_ppt_bullets(
        slide,
        PptInches(0.85),
        PptInches(1.1),
        PptInches(11.7),
        PptInches(5.8),
        [
            "完成基于 PyTorch 的 Transformer 中英双向机器翻译完整流程。",
            "共完成 6 组 node13 正式策略实验，并补充 node12 模型容量消融结果。",
            "zh2en baseline test BLEU=14.80，达到课程要求附近的官方 BLEU 水平。",
            "标签平滑在两个方向上均带来小幅稳定收益。",
            "warmup 缩短到 2000 未提升最终 test BLEU，baseline 是最均衡方案。",
            "后续可从更强分词、覆盖复制机制和长句约束解码等方向继续改进。",
        ],
        21,
    )

    presentation.save(output_path)


def verify_generated_files(word_path: Path, ppt_path: Path, expected_slides: int = 10) -> None:
    if not word_path.exists() or word_path.stat().st_size == 0:
        raise FileNotFoundError(f"Word report was not generated correctly: {word_path}")
    if not ppt_path.exists() or ppt_path.stat().st_size == 0:
        raise FileNotFoundError(f"PPT report was not generated correctly: {ppt_path}")

    document = Document(word_path)
    presentation = Presentation(ppt_path)
    image_count = sum(1 for rel in document.part.rels.values() if "image" in rel.reltype)
    if len(document.tables) < 1:
        raise ValueError("Generated Word report does not contain the strategy table.")
    if image_count < len(FIGURES):
        raise ValueError(f"Generated Word report embeds only {image_count} images, expected at least {len(FIGURES)}.")
    if len(presentation.slides) != expected_slides:
        raise ValueError(f"Generated PPT has {len(presentation.slides)} slides, expected {expected_slides}.")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    draft_path, summary_path, case_path, _, figure_paths = validate_inputs(project_root)
    summary_rows = read_strategy_summary(summary_path)
    case_items = read_case_examples(case_path)

    output_dir = project_root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    word_path = output_dir / WORD_OUTPUT
    ppt_path = output_dir / PPT_OUTPUT
    generate_word_report(word_path, draft_path, summary_rows, figure_paths)
    generate_ppt_report(ppt_path, summary_rows, case_items, figure_paths)
    verify_generated_files(word_path, ppt_path)

    print(f"Generated Word report: {word_path}")
    print(f"Generated PPT report: {ppt_path}")


if __name__ == "__main__":
    main()
