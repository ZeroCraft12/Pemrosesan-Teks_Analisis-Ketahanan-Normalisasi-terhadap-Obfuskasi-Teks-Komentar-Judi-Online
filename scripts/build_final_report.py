"""Build docs/Laporan_Akhir_Pemrosesan_Teks.docx and export PDF from verified project metrics.

Run with system Python (where python-docx and PyMuPDF/fitz are installed):
    python scripts/build_final_report.py --export-pdf
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DOCX = PROJECT_ROOT / "Format Laporan Akhir Text Processing.docx"
OUTPUT_DOCX = PROJECT_ROOT / "docs" / "Laporan_Akhir_Pemrosesan_Teks.docx"
OUTPUT_PDF = PROJECT_ROOT / "docs" / "Laporan_Akhir_Pemrosesan_Teks.pdf"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
VERIFIED_REFS_JSON = PROJECT_ROOT / "outputs" / "reports" / "verified_references.json"
NORM_SCRIPT = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"

DATASET_GITHUB_URL = (
    "https://github.com/ZeroCraft12/Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online.git"
)

FORBIDDEN_SLOP_PATTERNS = [
    r"\bmoreover\b",
    r"\bfurthermore\b",
    r"\bcrucial\b",
    r"\bdelve\b",
    r"\btestament\b",
    r"\btapestry\b",
    r"\bbeacon\b",
    r"\bseamless\b",
    r"\brevolutionary\b",
    r"\bcutting[- ]edge\b",
    r"\bnext[- ]generation\b",
    r"\bleverage\b",
    r"\bmyriad\b",
    r"\bplethora\b",
    r"\badditionally\b",
    r"\bin conclusion\b",
    r"di era digital saat ini",
    r"penting untuk dicatat",
    r"tidak dapat dipungkiri",
    r"menjembatani kesenjangan",
    r"terobosan revolusioner",
]

FORBIDDEN_TEMPLATE_NAMES = ("Guminta, 2026", "Nuraini, 2026", "Purnawan, 2026", "Laili, 2026")

FORBIDDEN_PROSE_SNAKE_CASE = (
    "unicode_styling",
    "space_split",
    "camelcase_merge",
    "combining_marks",
    "separator_split",
    "obfuscated_fn",
    "implicit_context_fn",
    "slang_hard_negative",
    "anti_judol_negation",
)

MODEL_DISPLAY_NAMES = {
    "tfidf_svm": "TF-IDF N-Gram + Linear SVM",
    "tfidf_mlp": "TF-IDF N-Gram + MLP",
    "fasttext_bilstm": "Custom FastText + Bi-LSTM",
    "indobert": "Fine-Tuned IndoBERT",
}

VARIANT_DISPLAY = {"raw": "Raw", "normalized": "Normalized"}


def fmt_id(val: float, decimals: int = 4) -> str:
    """Format floating-point value using Indonesian thousands dot and decimal comma."""
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int(val: int) -> str:
    """Format integer using Indonesian thousands separator dot."""
    return f"{val:,}".replace(",", ".")


def fmt_pct(ratio_or_pct: float, is_ratio: bool = True, decimals: int = 2) -> str:
    """Format percentage using Indonesian decimal comma."""
    val = ratio_or_pct * 100.0 if is_ratio else ratio_or_pct
    return f"{val:.{decimals}f}%".replace(".", ",")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_normalizer():
    spec = importlib.util.spec_from_file_location("norm02", NORM_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {NORM_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_4layer


def extract_template_gambar1() -> bytes:
    """Extract Gambar 1 PNG bytes directly from the read-only template archive."""
    with zipfile.ZipFile(TEMPLATE_DOCX, "r") as zf:
        return zf.read("word/media/image2.png")


def format_apa7_italics(ref: dict[str, Any]) -> str:
    """Add APA 7 italics to journal/volume/proceedings/preprint titles while keeping verified text exact."""
    cit = str(ref["corrected_apa_citation"])
    meta = ref["verified_metadata"]
    venue = str(meta["venue"])
    title = str(meta["title"])
    vol = meta.get("volume")
    issue = meta.get("issue")

    if vol is not None:
        # Journal article: italicize journal name and volume number (issue stays regular)
        vol_issue = f"{vol}({issue})" if issue else str(vol)
        target = f"{venue}, {vol_issue}"
        replacement = f"*{venue}*, *{vol}*({issue})" if issue else f"*{venue}*, *{vol}*"
        assert target in cit, f"Expected {target!r} in {cit!r}"
        out = cit.replace(target, replacement, 1)
    elif "arXiv" in venue:
        # arXiv preprint: italicize article title per APA 7
        assert title in cit, f"Expected {title!r} in {cit!r}"
        out = cit.replace(title, f"*{title}*", 1)
    else:
        # Conference proceedings paper: italicize proceedings volume title after "In "
        target = f"In {venue}"
        assert target in cit, f"Expected {target!r} in {cit!r}"
        out = cit.replace(target, f"In *{venue}*", 1)

    assert out.replace("*", "") == cit, "APA 7 italicization altered citation characters!"
    return out


def clean_template_document() -> docx.Document:
    """Load template DOCX, preserve fonts/headers/footers/sectPr, and clear body blocks."""
    doc = docx.Document(str(TEMPLATE_DOCX))
    body = doc.element.body
    for child in list(body):
        if not child.tag.endswith("}sectPr"):
            body.remove(child)

    # Round float twip strings from Google Docs export so python-docx margin getters never fail
    sect_pr = doc.sections[0]._sectPr
    pg_mar = sect_pr.find(qn("w:pgMar"))
    if pg_mar is not None:
        pg_mar.set(qn("w:top"), "940")
        pg_mar.set(qn("w:bottom"), "800")
        pg_mar.set(qn("w:left"), "1020")
        pg_mar.set(qn("w:right"), "1100")
        pg_mar.set(qn("w:header"), "500")
        pg_mar.set(qn("w:footer"), "420")

    for style_name in ("normal", "Normal"):
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = "Open Sans"
            st.font.size = Pt(11)
            st.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
            rPr = st._element.get_or_add_rPr()
            rFonts = rPr.find(qn("w:rFonts"))
            if rFonts is None:
                rFonts = OxmlElement("w:rFonts")
                rPr.insert(0, rFonts)
            for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                rFonts.set(qn(attr), "Open Sans")
            st.paragraph_format.line_spacing = 1.0
            st.paragraph_format.space_before = Pt(0)
            st.paragraph_format.space_after = Pt(4)

    if "Heading 1" in doc.styles:
        h1 = doc.styles["Heading 1"]
        h1.font.name = "Open Sans"
        h1.font.size = Pt(11)
        h1.font.bold = True
        h1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        rPr = h1._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rFonts.set(qn(attr), "Open Sans")
        h1.paragraph_format.line_spacing = 1.0
        h1.paragraph_format.keep_with_next = True

    return doc


def set_run_font(
    run: docx.text.run.Run,
    size_pt: float = 11.0,
    bold: bool = False,
    italic: bool = False,
    color_rgb: tuple[int, int, int] = (0x11, 0x18, 0x27),
) -> None:
    run.font.name = "Open Sans"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(*color_rgb)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Open Sans")


def add_rich_runs(
    p: docx.text.paragraph.Paragraph,
    markup_text: str,
    size_pt: float = 11.0,
    base_bold: bool = False,
    allow_bold: bool = False,
    color_rgb: tuple[int, int, int] = (0x11, 0x18, 0x27),
) -> None:
    """Parse *italic* (and **bold** strictly when allow_bold=True) into Open Sans runs."""
    if not allow_bold and "**" in markup_text:
        raise ValueError(f"Inline bold '**' is forbidden in body paragraph: {markup_text[:100]!r}")

    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(markup_text):
        if m.start() > pos:
            r = p.add_run(markup_text[pos : m.start()])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, color_rgb=color_rgb)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            if not allow_bold:
                raise ValueError(f"Inline bold token forbidden here: {tok!r}")
            r = p.add_run(tok[2:-2])
            set_run_font(r, size_pt=size_pt, bold=True, italic=False, color_rgb=color_rgb)
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=True, color_rgb=color_rgb)
        pos = m.end()
    if pos < len(markup_text):
        r = p.add_run(markup_text[pos:])
        set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, color_rgb=color_rgb)


def add_body_para(
    doc: docx.Document,
    text: str,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0.0,
    space_after: float = 4.0,
    size_pt: float = 11.0,
    bold: bool = False,
    allow_bold: bool = False,
    keep_with_next: bool = False,
    left_indent_cm: float = 0.0,
    hanging_cm: float = 0.0,
) -> docx.text.paragraph.Paragraph:
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    if left_indent_cm:
        pf.left_indent = Cm(left_indent_cm)
    if hanging_cm:
        pf.first_line_indent = Cm(-hanging_cm)
    add_rich_runs(p, text, size_pt=size_pt, base_bold=bold, allow_bold=allow_bold)
    return p


def add_bab_heading(
    doc: docx.Document,
    title: str,
    space_before: float = 6.0,
    space_after: float = 4.0,
    page_break_before: bool = False,
) -> docx.text.paragraph.Paragraph:
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    pf.page_break_before = page_break_before
    r = p.add_run(title)
    set_run_font(r, size_pt=11.0, bold=True, color_rgb=(0x0F, 0x17, 0x2A))
    return p


def add_sub_heading(
    doc: docx.Document,
    title: str,
    space_before: float = 6.5,
    space_after: float = 2.5,
) -> docx.text.paragraph.Paragraph:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = True
    add_rich_runs(p, title, size_pt=11.0, base_bold=True, allow_bold=True, color_rgb=(0x0F, 0x17, 0x2A))
    return p


def add_numbered_item(
    doc: docx.Document,
    num_prefix: str,
    text: str,
    space_after: float = 3.0,
) -> docx.text.paragraph.Paragraph:
    return add_body_para(
        doc,
        f"{num_prefix} {text}",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_before=0.0,
        space_after=space_after,
        allow_bold=False,
        left_indent_cm=0.55,
        hanging_cm=0.55,
    )


def add_caption(
    doc: docx.Document,
    text: str,
    keep_with_next: bool = False,
    space_before: float = 2.5,
    space_after: float = 2.5,
) -> docx.text.paragraph.Paragraph:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    add_rich_runs(p, text, size_pt=10.0, base_bold=False, allow_bold=False, color_rgb=(0x1F, 0x29, 0x37))
    return p


def add_figure(
    doc: docx.Document,
    image_source: Path | bytes,
    caption: str,
    width_cm: float = 11.4,
) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p_img.paragraph_format
    pf.line_spacing = 1.0
    pf.space_before = Pt(2.5)
    pf.space_after = Pt(1.5)
    pf.keep_with_next = True
    run = p_img.add_run()
    if isinstance(image_source, bytes):
        run.add_picture(io.BytesIO(image_source), width=Cm(width_cm))
    else:
        run.add_picture(str(image_source), width=Cm(width_cm))
    add_caption(doc, caption, keep_with_next=False, space_before=0.0, space_after=4.0)


def style_cell_borders(cell: docx.table._Cell, border_color: str = "CBD5E1") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def set_cell_margins(cell: docx.table._Cell, top: int = 40, bottom: int = 40, left: int = 75, right: int = 75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def add_styled_table(
    doc: docx.Document,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    alignments: list[WD_ALIGN_PARAGRAPH] | None = None,
    font_size_pt: float = 9.0,
    header_fill: str = "E2E8F0",
    zebra_fill: str = "F8FAFC",
) -> docx.table.Table:
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    all_rows = [headers] + rows

    for r_idx, row_vals in enumerate(all_rows):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if r_idx == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        is_header = r_idx == 0
        fill_hex = header_fill if is_header else (zebra_fill if r_idx % 2 == 0 else None)

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            style_cell_borders(cell, border_color="94A3B8" if is_header else "CBD5E1")
            set_cell_margins(cell, top=36, bottom=36, left=65, right=65)
            if fill_hex:
                shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
                cell._tc.get_or_add_tcPr().append(shd)

            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if is_header:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif alignments and c_idx < len(alignments):
                p.alignment = alignments[c_idx]
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_rich_runs(
                p,
                val,
                size_pt=font_size_pt,
                base_bold=is_header,
                allow_bold=is_header,
                color_rgb=(0x0F, 0x17, 0x2A) if is_header else (0x11, 0x18, 0x27),
            )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3.5)
    return table


def build_report_docx(export_pdf: bool = False) -> dict[str, Any]:
    gold_audit = load_json(METRICS_DIR / "gold_standard_audit.json")
    norm_summary = load_json(METRICS_DIR / "normalization_summary.json")
    eda1 = load_json(METRICS_DIR / "eda_stage1_summary.json")
    eda2 = load_json(METRICS_DIR / "eda_stage2_summary.json")
    sparsity = load_json(METRICS_DIR / "eda_tfidf_sparsity.json")
    obf_domain_rows = load_csv(METRICS_DIR / "eda_obfuscation_by_domain.csv")
    text_len_rows = load_csv(METRICS_DIR / "eda_text_length_stats.csv")
    ablation_rows = load_csv(METRICS_DIR / "ablation_summary_table.csv")
    err_summary = load_json(METRICS_DIR / "error_analysis_summary.json")
    lda_summary = load_json(METRICS_DIR / "lda_coherence_summary.json")
    lda_topics_csv = load_csv(METRICS_DIR / "lda_top_keywords.csv")
    clustering = load_json(METRICS_DIR / "clustering_comparison.json")
    ext_results = load_json(METRICS_DIR / "external_test_results.json")
    deploy = load_json(METRICS_DIR / "deployment_benchmark.json")
    cv_splits = load_json(METRICS_DIR / "cv_splits_summary.json")
    verified_refs_data = load_json(VERIFIED_REFS_JSON)
    eval_indobert_raw = load_json(METRICS_DIR / "eval_indobert_raw.json")
    eval_indobert_norm = load_json(METRICS_DIR / "eval_indobert_normalized.json")
    eval_svm_norm = load_json(METRICS_DIR / "eval_tfidf_svm_normalized.json")
    eval_mlp_norm = load_json(METRICS_DIR / "eval_tfidf_mlp_normalized.json")
    eval_ft_norm = load_json(METRICS_DIR / "eval_fasttext_bilstm_normalized.json")

    normalize_4layer = load_normalizer()

    valid_refs = [r for r in verified_refs_data["references"] if r["status"] == "VALID"]
    assert len(valid_refs) == 10, f"Expected 10 valid refs, got {len(valid_refs)}"

    abl_map: dict[tuple[str, str], dict[str, str]] = {
        (row["model"], row["variant"]): row for row in ablation_rows
    }

    err_counts: dict[tuple[str, str, str], int] = {}
    err_tax: dict[tuple[str, str, str], int] = {}
    for entry in err_summary["taxonomy_breakdown"]:
        k_type = (entry["model"], entry["variant"], entry["error_type"])
        err_counts[k_type] = err_counts.get(k_type, 0) + int(entry["count"])
        err_tax[(entry["model"], entry["variant"], entry["error_taxonomy"])] = int(entry["count"])

    n_raw_total = int(norm_summary["total_input_rows"])
    n_raw_empty = int(norm_summary["dropped_empty_rows"])
    n_raw_active = int(norm_summary["normalized_rows"])
    n_raw_obf = int(norm_summary["obfuscated_rows"])
    n_gold_total = int(gold_audit["total_rows"])
    n_gold_pos = int(gold_audit["label_distribution"]["1"])
    n_gold_neg = int(gold_audit["label_distribution"]["0"])
    kappa_val = float(gold_audit["kappa_summary"]["kappa"])
    kappa_n = int(gold_audit["kappa_summary"]["n_overlap"])
    kappa_disagree = int(gold_audit["kappa_summary"]["n_disagreements"])
    llm_agree_pct = float(gold_audit["llm_vs_gold_agreement"]["agreement_rate"]) * 100.0
    n_unique_groups = int(cv_splits["unique_groups"])

    vs_neural = eda1["vocab_shrinkage_neural"]
    vs_lexical = eda1["vocab_shrinkage_lexical"]
    oov_neural = eda1["cross_fold_oov_neural"]
    oov_lexical = eda1["cross_fold_oov_lexical"]
    obf_gold = eda1["obfuscation_summary"]

    unk_raw_rate = float(eval_indobert_raw["extra"]["unk_token_rate"]) * 100.0
    unk_raw_cnt = int(eval_indobert_raw["extra"]["unk_token_count"])
    unk_raw_tok = int(eval_indobert_raw["extra"]["total_non_special_tokens"])
    unk_raw_samples_pct = float(eval_indobert_raw["extra"]["sample_with_unk_pct"])
    unk_norm_rate = float(eval_indobert_norm["extra"]["unk_token_rate"]) * 100.0
    unk_norm_cnt = int(eval_indobert_norm["extra"]["unk_token_count"])
    unk_norm_tok = int(eval_indobert_norm["extra"]["total_non_special_tokens"])
    unk_norm_samples = int(eval_indobert_norm["extra"]["samples_with_unk"])

    doc = clean_template_document()
    gambar1_bytes = extract_template_gambar1()

    allowed_full_bold_indices: set[int] = set()
    keyword_para_index: int | None = None

    # =========================================================================
    # TITLE & METADATA (Page 1)
    # =========================================================================
    p_title = add_body_para(
        doc,
        "Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: "
        "Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=3.0,
        size_pt=16.0,
        bold=True,
        allow_bold=True,
    )
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    assert p_title is not None

    add_body_para(
        doc,
        "Fathan Faqrurozi (107), Najwan Farhan Kusuma (045), Renaldo Agatha (211), Ariq Yusron (070)",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=1.5,
        size_pt=11.0,
    )
    add_body_para(
        doc,
        "Kelas 2025B",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=1.5,
        size_pt=11.0,
    )
    add_body_para(
        doc,
        "Dosen Pengampu Mata Kuliah: Dinda Galuh Guminta",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=6.0,
        size_pt=11.0,
    )

    # =========================================================================
    # ABSTRAK (<= 250 kata, Page 1)
    # =========================================================================
    add_bab_heading(doc, "Abstrak", space_before=2.0, space_after=3.5)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    abstrak_text = (
        f"Promosi judi daring pada kolom komentar YouTube Indonesia memanfaatkan *adversarial text obfuscation* "
        f"melalui font Unicode matematis, homoglif lintas alfabet, penyisipan karakter tak kasatmata, "
        f"fragmentasi spasi, penempelan *CamelCase*, serta *leetspeak* guna menembus filter kata kunci dan "
        f"merusak tokenisasi pemrosesan bahasa alami. Penelitian ini mengembangkan Pipa Normalisasi "
        f"Morfologi-Unicode 4 Lapis dan menguji dampaknya terhadap tiga generasi arsitektur deteksi pada "
        f"matriks ablasi 2x4 (*Raw* vs *Normalized*). Dari korpus primer {fmt_int(n_raw_total)} komentar "
        f"YouTube (93 video, 34 kanal, 5 domain), dibentuk *gold standard* berstrata sebanyak {fmt_int(n_gold_total)} "
        f"komentar yang diaudit manusia melalui Label Studio dengan reliabilitas Cohen's Kappa "
        f"{fmt_id(kappa_val, 4)}. Evaluasi 5-Fold *StratifiedGroupKFold* menunjukkan pipa 4 lapis menyusutkan "
        f"kosakata hingga {fmt_pct(vs_lexical['vocab_shrinkage_pct'], is_ratio=False)} serta menekan laju "
        f"token [UNK] IndoBERT dari {fmt_id(unk_raw_rate, 2)}% menjadi {fmt_id(unk_norm_rate, 4)}%. "
        f"Seluruh model meningkat konsisten setelah normalisasi: Fine-Tuned IndoBERT meraih MCC tertinggi "
        f"{fmt_id(float(abl_map[('indobert', 'normalized')]['mcc_mean']), 4)} (F1-Positif "
        f"{fmt_id(float(abl_map[('indobert', 'normalized')]['f1_pos_mean']), 4)}), diikuti TF-IDF SVM "
        f"{fmt_id(float(abl_map[('tfidf_svm', 'normalized')]['mcc_mean']), 4)} dan FastText-BiLSTM "
        f"{fmt_id(float(abl_map[('fasttext_bilstm', 'normalized')]['mcc_mean']), 4)}. Pada uji lintas "
        f"platform {fmt_int(ext_results['n_evaluated_rows'])} komentar TikTok dan X, TF-IDF SVM *Normalized* "
        f"paling tangguh dengan MCC {fmt_id(ext_results['results']['tfidf_svm_normalized']['metrics']['mcc'], 4)}, "
        f"ukuran artefak {fmt_id(deploy['tfidf_svm_normalized']['resources']['disk_artifact_size_mb'], 2)} MB, "
        f"dan *throughput* {fmt_id(deploy['tfidf_svm_normalized']['batch_32']['end_to_end_throughput_cps'], 2)} "
        f"komentar/detik. Pemodelan LDA (*K*={lda_summary['best_k']}, *Coherence* "
        f"{fmt_id(lda_summary['best_coherence_cv'], 4)}) dan DBSCAN (*Silhouette* "
        f"{fmt_id(clustering['representations']['tfidf_svd']['dbscan']['best']['silhouette_score'], 4)}) "
        f"memetakan tujuh modus promosi bot serta klaster *template* padat."
    )
    add_body_para(doc, abstrak_text, space_after=3.5)
    add_body_para(
        doc,
        "**Kata kunci:** *Adversarial Obfuscation*, FastText-BiLSTM, IndoBERT, Judi Daring, Normalisasi Morfologi-Unicode",
        space_after=5.0,
        allow_bold=True,
    )
    keyword_para_index = len(doc.paragraphs) - 1

    # =========================================================================
    # BAB 1 PENDAHULUAN (<= 1000 kata, Pages 1-2)
    # =========================================================================
    add_bab_heading(doc, "BAB 1 Pendahuluan", space_before=6.0, space_after=4.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    bab1_paras: list[str] = [
        (
            "Promosi judi daring (*judol*) membanjiri kolom komentar video YouTube Indonesia melalui jaringan bot "
            "otomatis yang menargetkan konten populer lintas topik (Ammar et al., 2025). Jaringan bot tersebut "
            "mengakali filter kata kunci platform dengan menerapkan *adversarial text obfuscation*, yakni "
            "memodifikasi bentuk permukaan karakter tanpa mengubah keterbacaan pesan bagi manusia "
            "(Boucher et al., 2022; Bitton et al., 2022). Pengamatan langsung pada korpus primer penelitian "
            "ini menemukan lima pola utama di lapangan: gaya huruf Unicode matematis dan terkurung "
            "(seperti ❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ dan 🅿️🆄🅻🅰️🆄🆆🅸🅽), substitusi homoglif lintas alfabet Sirilik "
            "maupun Yunani (seperti huruf Я pada 𝘼𝐸ЯО88 atau ρ dan υ pada ρüℓAυ777), garis bawah "
            "penghubung U+035F serta pemisahan spasi (de po 50), aglutinasi *CamelCase* (diPulau777), "
            "dan pembajakan semantik (*semantic hijacking*) terhadap istilah slang sah seperti gacor dan menang "
            "pada diskusi olahraga maupun kanal sah Sport77."
        ),
        (
            "Manipulasi ortografi tersebut menimbulkan permasalahan nyata berupa meledaknya kosakata asing "
            "(*out-of-vocabulary* atau OOV) dan terpecahnya unit sub-kata pada tokenizer standar, sehingga "
            "pencocokan aturan maupun model klasifikasi konvensional gagal mengenali merek situs terobfuskasi "
            "(Boucher et al., 2022; Prakoso et al., 2025). Kehadiran karakter *zero-width space* (U+200B) "
            "bawaan fitur balasan @username YouTube serta komentar edukasi anti-judi yang memuat kata pemicu "
            "seperti stop deposit turut memicu kesalahan deteksi positif palsu."
        ),
        (
            "Dari sisi urgensi dan dampak, paparan masif promosi judi tanpa penyaringan di ruang publik digital "
            "menjerat kalangan rentan ke dalam kerugian finansial, kecanduan patologis, serta mengikis kualitas "
            "diskusi daring di Indonesia (Anderson et al., 2026). Secara teknis, serangan karakter adversarial "
            "membuat akurasi detektor merosot tajam pada data nyata apabila pertahanan sistem hanya bertumpu pada "
            "bobot model tanpa normalisasi masukan yang terstruktur (Chiuseni et al., 2026; Mady et al., 2026)."
        ),
        (
            "Pemilihan metode dalam penelitian ini bertumpu pada pengujian langsung dilema utama rekayasa "
            "pemrosesan teks, yaitu apakah derau obfuskasi lebih efektif ditangani pada tahap praproses atau "
            "diserahkan kepada kapasitas representasi model. Studi terdahulu menunjukkan bahwa normalisasi "
            "adversarial mampu memulihkan ketahanan klasifikasi terhadap serangan berbasis karakter (Bitton et al., 2022; "
            "Anderson et al., 2026). Arsitektur sekuensial Bi-LSTM efektif menangkap konteks bahasa informal "
            "Indonesia pada data tidak seimbang (Ammar et al., 2025; Glenn et al., 2023), sedangkan model "
            "*transformer* bahasa Indonesia unggul dalam menangkap makna kontekstual percakapan media sosial "
            "(Koto et al., 2021; Prakoso et al., 2025; Santosa et al., 2025). Oleh karena itu, penelitian ini "
            "menggabungkan Pipa Normalisasi Morfologi-Unicode 4 Lapis dengan evaluasi ablasi lintas tiga "
            "generasi paradigma representasi: fitur leksikal jarang TF-IDF (Word dan Character N-Gram) bersama "
            "Linear SVM serta MLP, representasi sub-kata padat *Custom FastText* bersama Bi-LSTM dari nol, dan "
            "Fine-Tuned IndoBERT (Mady et al., 2026)."
        ),
    ]
    for txt in bab1_paras:
        add_body_para(doc, txt, space_after=4.0)

    rumusan_lead = "Berdasarkan latar belakang tersebut, rumusan masalah penelitian ini dirumuskan sebagai berikut:"
    add_body_para(doc, rumusan_lead, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=1.5, space_after=2.5, keep_with_next=True)
    rumusan_items = [
        "Seberapa besar peningkatan metrik *Matthews Correlation Coefficient* (MCC) dan *F1-Score* ketika Pipa Normalisasi Morfologi-Unicode 4 Lapis diterapkan dibandingkan teks mentah (*Raw* vs *Normalized*)?",
        "Bagaimana perbandingan kinerja klasifikasi antara TF-IDF N-Gram (Linear SVM dan MLP), Custom FastText + Bi-LSTM, dan Fine-Tuned IndoBERT pada komentar YouTube yang mengandung obfuskasi adversarial?",
        "Bagaimana pertukaran (*trade-off*) antara kualitas deteksi dan profil kelayakan produksi (latensi inferensi per komentar, *throughput*, utilisasi CPU, konsumsi RAM/VRAM, dan ukuran artefak) dari ketiga generasi arsitektur?",
        "Bagaimana peta modus operasional bot promosi judi daring berdasarkan *Latent Dirichlet Allocation* (LDA) dan *Text Clustering*, struktur *Semantic Hijacking*, serta ketahanan generalisasi model pada komentar lintas platform (TikTok dan X)?",
    ]
    for i, item in enumerate(rumusan_items, 1):
        add_numbered_item(doc, f"{i}.", item, space_after=2.5)

    tujuan_lead = "Tujuan penelitian ini adalah sebagai berikut:"
    add_body_para(doc, tujuan_lead, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=2.0, space_after=2.5, keep_with_next=True)
    tujuan_items = [
        "Merancang dan menguji modul Pipa Normalisasi Morfologi-Unicode 4 Lapis yang memulihkan token terobfuskasi sekaligus menjaga entitas dan negasi kontekstual yang sah.",
        "Mengevaluasi ketahanan tiga generasi model klasifikasi teks secara adil melalui eksperimen ablasi *Raw* vs *Normalized* berbasis *StratifiedGroupKFold* 5-Fold CV.",
        "Mengukur profil biaya komputasi dan kesiapan produksi tiap model pada skenario inferensi tunggal maupun pemrosesan massal.",
        "Memetakan taksonomi modus spam bot melalui LDA serta *clustering* pada subset positif dan mengukur transferabilitas *zero-shot* ke komentar TikTok dan X.",
    ]
    for i, item in enumerate(tujuan_items, 1):
        add_numbered_item(doc, f"{i}.", item, space_after=2.5)

    # =========================================================================
    # BAB 2 METODOLOGI PENELITIAN (Starts on New Page)
    # =========================================================================
    add_bab_heading(doc, "BAB 2 Metodologi Penelitian", space_before=0.0, space_after=4.0, page_break_before=True)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    add_sub_heading(doc, "A. *Adversarial Text Obfuscation* pada Komentar Judi Daring", space_before=4.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "*Adversarial text obfuscation* merupakan perubahan ortografi yang disengaja oleh pengirim pesan agar "
        "algoritma penyaring gagal mengenali pola berbahaya sementara pembaca manusia tetap memahami ajakan "
        "promosi (Boucher et al., 2022; Chiuseni et al., 2026). Dalam ekosistem YouTube Indonesia, bot promosi "
        "memanfaatkan kombinasi tujuh mekanisme obfuskasi: gaya huruf Unicode *Mathematical Alphanumeric* dan "
        "*Enclosed Alphanumerics*, substitusi homoglif Sirilik dan Yunani yang identik secara visual dengan "
        "huruf Latin, penambahan tanda gabung diakritik bertumpuk (*combining marks* seperti U+035F), pemecahan "
        "karakter dengan pemisah simbol (/._|), pemisahan spasi suku kata, penggabungan *CamelCase* maupun "
        "prefiks tanpa spasi, serta penggantian huruf menjadi angka (*leetspeak*) (Prakoso et al., 2025). "
        "Selain manipulasi karakter, promotor juga membajak kosakata komunitas gim dan sepak bola seperti "
        "gacor, menang, dan cuan sehingga detektor sederhana kesulitan membedakan komentar penggemar "
        "dari spam promosi (Ammar et al., 2025; Santosa et al., 2025).",
    )

    add_sub_heading(doc, "B. Pipa Normalisasi 4 Lapis dan Komparasi Model Klasifikasi")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Penelitian ini mengimplementasikan dua jalur praproses pada modul src/02_normalization_pipeline.py untuk "
        "uji ablasi yang adil (Bitton et al., 2022; Mady et al., 2026). Jalur *baseline* (normalize_raw_minimal) "
        "hanya membersihkan karakter kontrol dan spasi berlebih sehingga seluruh obfuskasi tetap utuh. Jalur "
        "usulan (normalize_4layer) mengeksekusi empat lapisan berurutan: Lapis 1 menghapus karakter tak kasatmata "
        "(U+200B sampai U+200D, U+FEFF, U+2060, U+00AD), memetakan simbol *Regional Indicator*, huruf terkurung "
        "(*enclosed*), *small caps*, serta *letterlike* ke ASCII dasar, lalu menerapkan normalisasi NFKD dan membuang "
        "kategori tanda gabung Mn. Lapis 2 mengonversi homoglif Sirilik (Я, О, А, Е, Р) dan Yunani (ρ, υ, τ, α, ω) "
        "ke huruf Latin resmi. Lapis 3 menyatukan pemisah simbol, menggabungkan pecahan spasi satu sampai dua "
        "huruf tanpa menyatukan kata hubung sah (di, ke, yg, gk), memecah batas *CamelCase* serta prefiks menempel "
        "(diPulau777 menjadi di pulau777), lalu memperbaiki *leetspeak* berbasis konteks huruf sembari melindungi "
        "sufiks situs judi (777, 4d, 46), skor pertandingan (2-1), tahun, dan daftar entitas sah (*whitelist* "
        "seperti sport77 dan liga1). Lapis 4 meringkas pengulangan huruf berlebih, menstandarkan slang fonetik domain "
        "(gacir menjadi gacor, jepe menjadi jp, wede menjadi wd), dan menerapkan dua profil keluaran: profil "
        "leksikal (untuk TF-IDF dan LDA) melakukan penghapusan *stopword* serta *stemming* Sastrawi sambil "
        "melindungi kata negasi kritis (stop, berhenti, jangan, bukan, anti, blokir), sedangkan profil neural "
        "(untuk Bi-LSTM dan IndoBERT) menjaga keutuhan kata tugas dan negasi sintaksis.",
    )
    add_body_para(
        doc,
        "Tiga generasi arsitektur dibandingkan pada skenario *Raw* dan *Normalized* dengan pembagian identik "
        "*StratifiedGroupKFold* 5-Fold CV (seed = 42) berdasarkan kunci teks ternormalisasi agar komentar "
        "duplikat jaringan bot tidak bocor ke data validasi. Generasi 1 (Leksikal Jarang) memadukan "
        "TfidfVectorizer kata 1-2 gram dan karakter (char_wb) 3-5 gram (maksimal 25.000 fitur, sublinear_tf=True, "
        "di-*fit* hanya pada *train fold*) dengan Linear SVM (bobot kelas seimbang, kalibrasi sigmoid, "
        "tuning C ∈ {0,1; 0,5; 1,0; 2,0}) dan PyTorch MLP (dua lapis tersembunyi 256-128, Dropout 0,3, "
        "BCEWithLogitsLoss berbobot kelas) (Prakoso et al., 2025). Generasi 2 (Sub-Kata Sekuensial) melatih "
        "Custom FastText *unsupervised* (skip-gram, n-gram 3-5, dimensi 200, 10 epoch) dari nol secara terpisah "
        "pada korpus mentah dan ternormalisasi, diikuti arsitektur Bi-LSTM 2 lapis (hidden_size=128, "
        "SpatialDropout1D, gabungan Global Max dan Average Pooling, max_len=96) dengan bobot ketidakseimbangan "
        "kelas (Ammar et al., 2025; Glenn et al., 2023). Generasi 3 (Transformer Kontekstual) melakukan "
        "*fine-tuning* IndoBERT (indobenchmark/indobert-base-p1, max_length=128, token [CLS], optimizer AdamW, "
        "learning rate 2×10⁻⁵, *weighted cross-entropy*) (Anderson et al., 2026; Koto et al., 2021). "
        "Evaluasi berfokus pada *Matthews Correlation Coefficient* (MCC) dan F1-Positif karena distribusi kelas "
        "tidak seimbang (Ammar et al., 2025; Santosa et al., 2025).",
    )

    add_sub_heading(doc, "C. Dataset Penelitian")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Korpus primer raw_youtube_comments_v2_extra.csv dikumpulkan dari kolom komentar dan balasan YouTube "
        "Indonesia secara otomatis tanpa mengubah isi asli (*immutable*). Korpus ini mencakup {n_raw_total} "
        "komentar unik ({n_raw_active} baris aktif setelah menyisihkan {n_raw_empty} baris kosong) dari 93 video "
        "dan 34 kanal pada rentang publikasi video 4 September 2017 hingga 22 November 2026, terbagi ke dalam "
        "5 domain: Gaming Esports (31 video, 16.748 komentar), Umum/Snowball (17 video, 11.324 komentar), "
        "Kuliner & Hiburan Umum (17 video, 10.510 komentar), Sepak Bola & Podcast Olahraga (24 video, 7.646 komentar), "
        "dan Politik & Debat Live (4 video, 3.209 komentar). Korpus tambahan gelombang awal "
        "(raw_youtube_comments.csv, 31.629 baris) digabungkan menjadi 81.066 baris (81.044 non-kosong) "
        "khusus untuk melatih representasi FastText secara *unsupervised* tanpa label.".format(
            n_raw_total=fmt_int(n_raw_total),
            n_raw_active=fmt_int(n_raw_active),
            n_raw_empty=fmt_int(n_raw_empty),
        )
    )
    add_body_para(
        doc,
        "Dari korpus aktif dibentuk *working dataset* berstrata sebanyak {n_gold} komentar (seed = 42): "
        "2.500 sampel acak berstrata lintas domain, 1.500 kandidat unik promosi judi daring, serta 1.000 "
        "*hard negatives* yang memuat kata pemicu (gacor, menang, dewa, sport77) atau gaya Unicode non-judi. "
        "Pra-pelabelan awal dilakukan secara *zero-shot* menggunakan model bahasa besar (tingkat kesepakatan "
        "dengan label akhir mencapai {llm_pct}), lalu seluruh 5.000 baris diaudit manual oleh empat anggota tim "
        "melalui Label Studio (Santosa et al., 2025). Pengujian reliabilitas antar-anotator pada {kn} sampel "
        "tumpang tindih menghasilkan Cohen's Kappa sebesar {kval} (hanya {kd} perbedaan yang diselesaikan "
        "melalui konsensus). Dataset *gold standard* final terdiri atas {npos} komentar Judol (32,54%) dan "
        "{nneg} komentar Non-Judol (67,46%) dengan {ngrp} grup unik tanpa kebocoran antar-*fold*. Untuk "
        "evaluasi transferabilitas lintas platform, dikumpulkan pula *External Test Set* berlabel sebanyak "
        "{next_n} komentar dari TikTok (105 komentar: 8 Judol, 97 Non-Judol) dan X (135 komentar: 72 Judol, "
        "63 Non-Judol). Seluruh dataset tersedia terbuka pada repositori GitHub berikut:".format(
            n_gold=fmt_int(n_gold_total),
            llm_pct=fmt_pct(llm_agree_pct, is_ratio=False),
            kn=fmt_int(kappa_n),
            kval=fmt_id(kappa_val, 4),
            kd=kappa_disagree,
            npos=fmt_int(n_gold_pos),
            nneg=fmt_int(n_gold_neg),
            ngrp=fmt_int(n_unique_groups),
            next_n=fmt_int(ext_results["n_evaluated_rows"]),
        ),
        space_after=2.0,
    )
    add_body_para(
        doc,
        DATASET_GITHUB_URL,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=4.0,
    )

    add_sub_heading(doc, "D. Variabel Penelitian")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Variabel yang diamati dalam eksperimen ablasi, evaluasi lintas platform, dan pengujian kelayakan produksi "
        "dirangkum pada Tabel 1.",
        space_after=2.0,
        keep_with_next=True,
    )
    add_caption(doc, "Tabel 1. Variabel Penelitian", keep_with_next=True, space_before=1.0, space_after=2.0)
    var_headers = ["Simbol", "Nama Variabel", "Satuan / Skala", "Tipe / Peran dalam Eksperimen"]
    var_rows = [
        ["X1", "Skenario Praproses Teks", "Kategorik (Raw vs 4-Layer Norm)", "Variabel Independen (Ablasi jalur lexical & neural)"],
        ["X2", "Arsitektur Model Klasifikasi", "Kategorik (4 model dalam 3 generasi)", "Variabel Independen (SVM, MLP, Bi-LSTM, IndoBERT)"],
        ["X3", "Profil Fitur Obfuskasi & Teks", "Frekuensi token, OOV, [UNK], panjang", "Variabel Antara / Mekanistik tahap EDA"],
        ["Y", "Label Klasifikasi Komentar", "Biner (0 = Non-Judol, 1 = Judol)", "Variabel Dependen (Gold Standard & TikTok/X)"],
        ["Z1", "Kinerja Deteksi & Generalisasi", "Skor [0-1] (MCC, F1, PR-AUC)", "Variabel Evaluasi (5-Fold CV & External Test)"],
        ["Z2", "Kelayakan Komputasi Produksi", "ms, komen/detik, %, MB", "Variabel Evaluasi (Latensi, Throughput, RAM, VRAM)"],
    ]
    add_styled_table(
        doc,
        var_headers,
        var_rows,
        col_widths_cm=[1.6, 4.7, 4.6, 6.2],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=9.0,
    )

    add_sub_heading(doc, "E. Langkah Penelitian")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Penelitian berjalan dalam lima tahap berurutan: (1) akuisisi korpus mentah YouTube multi-domain; "
        "(2) pembentukan 5.000 sampel berstrata, pra-pelabelan LLM, dan audit Label Studio; (3) penerapan "
        "jalur paralel *Raw Minimal* vs *Pipa Normalisasi 4 Lapis* beserta EDA tahap 1; (4) rekayasa fitur dan "
        "eksperimen ablasi menggunakan *StratifiedGroupKFold* 5-Fold CV (proposal awal merancang ablasi 2x3 "
        "berdasarkan tiga generasi model, kemudian diperluas pada implementasi akhir menjadi matriks penuh 2x4 "
        "dengan memisahkan Linear SVM dan MLP); serta (5) *error analysis*, LDA serta *clustering* pada subset "
        "positif, uji lintas platform TikTok/X, dan *deployment profiling*. Kaidah simbol alur mengacu pada "
        "Gambar 1 dan diagram alur penelitian disajikan pada Gambar 2.",
    )
    add_figure(doc, gambar1_bytes, "Gambar 1. Aturan Diagram Alur Penelitian", width_cm=10.6)
    add_figure(
        doc,
        FIGURES_DIR / "proposal_flowchart_gambar2.png",
        "Gambar 2. Diagram Alur Penelitian",
        width_cm=11.4,
    )

    # =========================================================================
    # BAB 3 HASIL DAN PEMBAHASAN (Starts on New Page)
    # =========================================================================
    add_bab_heading(doc, "BAB 3 Hasil dan Pembahasan", space_before=0.0, space_after=4.0, page_break_before=True)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    add_sub_heading(doc, "A. *Exploratory Data Analysis* (EDA)", space_before=4.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Audit pada 5.000 komentar *gold standard* menunjukkan {obf_n} komentar ({obf_pct}) mengandung "
        "minimal satu bentuk obfuskasi adversarial. Ketimpangan antar-kelas sangat tajam: 83,65% komentar "
        "Judol ({obf_pos}/{npos}) memakai obfuskasi, sedangkan pada komentar Non-Judol hanya 7,50% "
        "({obf_neg}/{nneg}) yang memakai variasi karakter serupa, umumnya berupa gaya font ekspresif pengguna "
        "biasa. Rincian tujuh jenis obfuskasi pada 5.000 sampel didominasi *gaya huruf Unicode* ({u_cnt} kasus), "
        "diikuti *pemisahan spasi* ({sp_cnt}), *penggabungan CamelCase* ({cc_cnt}), *leetspeak* ({lt_cnt}), "
        "*tanda gabung Unicode* ({cm_cnt}), *homoglif* ({hg_cnt}), dan *pemisah simbol* ({sep_cnt}). Lintas "
        "domain (Gambar 3), proporsi obfuskasi tertinggi muncul pada Gaming Esports ({g_pct}) dan "
        "Sepak Bola & Podcast Olahraga ({s_pct}), diikuti Kuliner & Hiburan Umum ({k_pct}), "
        "Umum/Snowball ({u_pct}), serta paling rendah pada Politik & Debat Live ({p_pct}).".format(
            obf_n=fmt_int(obf_gold["obfuscated_rows"]),
            obf_pct=fmt_pct(obf_gold["obfuscated_pct"], is_ratio=False),
            obf_pos=fmt_int(obf_gold["by_label"]["1"]["obfuscated_rows"]),
            npos=fmt_int(n_gold_pos),
            obf_neg=fmt_int(obf_gold["by_label"]["0"]["obfuscated_rows"]),
            nneg=fmt_int(n_gold_neg),
            u_cnt=fmt_int(obf_gold["overall_type_counts"]["unicode_styling"]),
            sp_cnt=fmt_int(obf_gold["overall_type_counts"]["space_split"]),
            cc_cnt=fmt_int(obf_gold["overall_type_counts"]["camelcase_merge"]),
            lt_cnt=fmt_int(obf_gold["overall_type_counts"]["leetspeak"]),
            cm_cnt=fmt_int(obf_gold["overall_type_counts"]["combining_marks"]),
            hg_cnt=fmt_int(obf_gold["overall_type_counts"]["homoglyph"]),
            sep_cnt=fmt_int(obf_gold["overall_type_counts"]["separator_split"]),
            g_pct=fmt_pct(float(obf_domain_rows[0]["obfuscated_pct"]), is_ratio=False),
            s_pct=fmt_pct(float(obf_domain_rows[3]["obfuscated_pct"]), is_ratio=False),
            k_pct=fmt_pct(float(obf_domain_rows[1]["obfuscated_pct"]), is_ratio=False),
            u_pct=fmt_pct(float(obf_domain_rows[4]["obfuscated_pct"]), is_ratio=False),
            p_pct=fmt_pct(float(obf_domain_rows[2]["obfuscated_pct"]), is_ratio=False),
        )
    )
    tlen_map = {(r["subset"], r["metric"]): r for r in text_len_rows}
    add_body_para(
        doc,
        "Analisis panjang komentar menunjukkan pesan promosi bot cenderung ringkas dan terstandar: panjang "
        "mentah komentar Judol memiliki rata-rata {j_mean_c} karakter (median {j_med_c}, P95 {j_p95_c}) dan "
        "{j_mean_w} kata (median {j_med_w}, P95 {j_p95_w}), jauh lebih seragam daripada komentar Non-Judol "
        "(rata-rata {nj_mean_c} karakter, P95 {nj_p95_c}, maksimum {nj_max_c} karakter). Karena P95 keseluruhan "
        "korpus adalah 32 kata, penetapan panjang sekuens maksimal 96 token pada Bi-LSTM dan 128 token pada "
        "IndoBERT sudah mencakup hampir seluruh korpus tanpa pemotongan informasi promosi.".format(
            j_mean_c=fmt_id(float(tlen_map[("judol_1", "raw_char_len")]["mean"]), 2),
            j_med_c=int(float(tlen_map[("judol_1", "raw_char_len")]["median"])),
            j_p95_c=int(float(tlen_map[("judol_1", "raw_char_len")]["p95"])),
            j_mean_w=fmt_id(float(tlen_map[("judol_1", "raw_word_len")]["mean"]), 2),
            j_med_w=int(float(tlen_map[("judol_1", "raw_word_len")]["median"])),
            j_p95_w=int(float(tlen_map[("judol_1", "raw_word_len")]["p95"])),
            nj_mean_c=fmt_id(float(tlen_map[("non_judol_0", "raw_char_len")]["mean"]), 2),
            nj_p95_c=int(float(tlen_map[("non_judol_0", "raw_char_len")]["p95"])),
            nj_max_c=fmt_int(int(float(tlen_map[("non_judol_0", "raw_char_len")]["max"]))),
        )
    )
    add_figure(
        doc,
        FIGURES_DIR / "eda_obfuscation_by_domain.png",
        "Gambar 3. Distribusi 7 Jenis Obfuskasi Lintas 5 Domain YouTube",
        width_cm=11.4,
    )

    add_sub_heading(doc, "B. *Pre-processing* (Dampak Pipa Normalisasi 4 Lapis)")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Pipa Normalisasi Morfologi-Unicode 4 Lapis lulus 91 kasus uji unit otomatis (pytest) yang "
        "memverifikasi pemulihan seluruh jenis obfuskasi, perlindungan *whitelist* (sport77, liga1, skor 2-1), "
        "dan sifat idempoten. Pada keseluruhan korpus aktif ({n_act} komentar), teridentifikasi {n_obf} komentar "
        "terobfuskasi dengan kemunculan dominan *gaya huruf Unicode* ({u_full}), *penggabungan CamelCase* "
        "({c_full}), dan *pemisahan spasi* ({s_full}). Pada dataset *gold standard*, penyusutan kosakata "
        "(*vocabulary shrinkage*) mencapai {vs_n_pct} pada profil neural (dari {raw_v} menjadi {norm_n_v} kata unik) "
        "dan {vs_l_pct} pada profil leksikal (menjadi {norm_l_v} kata unik). Akibatnya, rata-rata laju token OOV "
        "lintas 5 fold (Gambar 4) turun relatif sebesar {oov_n_drop} pada profil neural (dari {oov_raw} menjadi "
        "{oov_norm}) dan {oov_l_drop} pada profil leksikal (menjadi {oov_lex}).".format(
            n_act=fmt_int(n_raw_active),
            n_obf=fmt_int(n_raw_obf),
            u_full=fmt_int(norm_summary["obfuscation_type_counts"]["unicode_styling"]),
            c_full=fmt_int(norm_summary["obfuscation_type_counts"]["camelcase_merge"]),
            s_full=fmt_int(norm_summary["obfuscation_type_counts"]["space_split"]),
            vs_n_pct=fmt_pct(vs_neural["vocab_shrinkage_pct"], is_ratio=False),
            raw_v=fmt_int(vs_neural["raw_vocab_size"]),
            norm_n_v=fmt_int(vs_neural["norm_vocab_size"]),
            vs_l_pct=fmt_pct(vs_lexical["vocab_shrinkage_pct"], is_ratio=False),
            norm_l_v=fmt_int(vs_lexical["norm_vocab_size"]),
            oov_n_drop=fmt_pct(oov_neural["oov_token_reduction_pct"], is_ratio=False),
            oov_raw=fmt_pct(oov_neural["raw_mean_oov_token_rate"], is_ratio=True),
            oov_norm=fmt_pct(oov_neural["norm_mean_oov_token_rate"], is_ratio=True),
            oov_l_drop=fmt_pct(oov_lexical["oov_token_reduction_pct"], is_ratio=False),
            oov_lex=fmt_pct(oov_lexical["norm_mean_oov_token_rate"], is_ratio=True),
        )
    )
    add_body_para(
        doc,
        "Bukti mekanistik paling menentukan terlihat pada tokenisasi *WordPiece* IndoBERT: pada jalur *Raw*, "
        "sebesar {unk_r} token ({unk_rc} dari {unk_rt} token non-spesial) berubah menjadi token hilang "
        "[UNK], memengaruhi {unk_sp} komentar dalam korpus latih dan uji. Setelah melewati Normalisasi "
        "4 Lapis, laju [UNK] merosot menjadi hanya {unk_n} ({unk_nc} dari {unk_nt} token pada hanya "
        "{unk_ns} komentar), sehingga konteks semantik merek situs terobfuskasi dapat dibaca utuh oleh mekanisme "
        "*self-attention*.".format(
            unk_r=fmt_pct(unk_raw_rate, is_ratio=False, decimals=2),
            unk_rc=fmt_int(unk_raw_cnt),
            unk_rt=fmt_int(unk_raw_tok),
            unk_sp=fmt_pct(unk_raw_samples_pct, is_ratio=False, decimals=2),
            unk_n=fmt_pct(unk_norm_rate, is_ratio=False, decimals=4),
            unk_nc=unk_norm_cnt,
            unk_nt=fmt_int(unk_norm_tok),
            unk_ns=unk_norm_samples,
        )
    )
    add_figure(
        doc,
        FIGURES_DIR / "eda_vocab_oov_shrinkage.png",
        "Gambar 4. Penyusutan Kosakata dan Laju OOV Lintas 5 Fold (Raw vs 4-Layer Normalized)",
        width_cm=11.4,
    )

    add_sub_heading(doc, "C. *Feature Engineering*")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Pada cabang representasi leksikal TF-IDF (25.000 fitur gabungan Word dan Char N-Gram), normalisasi "
        "4 lapis menurunkan rata-rata entri tak-nol per komentar sebesar 28,68% dari {nnz_raw_avg} "
        "({nnz_raw_tot} entri, *sparsity* {sp_raw}) menjadi {nnz_norm_avg} ({nnz_norm_tot} entri, "
        "*sparsity* {sp_norm}). Penurunan ini menegaskan bahwa pecahan ejaan artifisial yang semula mencemari "
        "ribuan kolom *n-gram* telah menyatu menjadi representasi leksikal yang lebih bersih.".format(
            nnz_raw_avg=fmt_id(sparsity["raw"]["avg_nonzero_per_doc"], 2),
            nnz_raw_tot=fmt_int(sparsity["raw"]["nnz"]),
            sp_raw=fmt_pct(sparsity["raw"]["sparsity_pct"], is_ratio=False, decimals=4),
            nnz_norm_avg=fmt_id(sparsity["normalized_lexical"]["avg_nonzero_per_doc"], 2),
            nnz_norm_tot=fmt_int(sparsity["normalized_lexical"]["nnz"]),
            sp_norm=fmt_pct(sparsity["normalized_lexical"]["sparsity_pct"], is_ratio=False, decimals=4),
        ),
    )

    nn = eda2["fasttext_analysis"]["neighbors"]
    add_body_para(
        doc,
        "Analisis kedekatan vektor Custom FastText 200 dimensi (kosakata {ft_v} kata dari {ft_d} dokumen "
        "korpus *unsupervised*) memetakan pola *Semantic Hijacking* secara kuantitatif (Gambar 5). Nilai *Cosine Similarity* "
        "tertinggi pada kata target pulauwin mengikat varian berimbuhan angka bot (0701pulauwin = {pwin1}, "
        "0233pulauwin = {pwin2}), demikian pula pulau777 dengan pulau77 ({p777_1}) dan pulau777atas "
        "({p777_2}). Kata slang komunitas gacor menarik varian ejaan fonetik gacorr ({gac1}) dan gacur "
        "({gac2}) sekaligus berdekatan dengan nama situs slot hoki777 ({gac5}), sementara entitas sah "
        "sport77 tetap terisolasi bersama sports ({sp1}), sport ({sp2}), dan sportif ({sp4}).".format(
            ft_v=fmt_int(eda2["fasttext_analysis"]["vocab_size"]),
            ft_d=fmt_int(eda2["fasttext_analysis"]["corpus_docs"]),
            pwin1=fmt_id(nn["pulauwin"][0]["cosine_similarity"], 4),
            pwin2=fmt_id(nn["pulauwin"][1]["cosine_similarity"], 4),
            p777_1=fmt_id(nn["pulau777"][0]["cosine_similarity"], 4),
            p777_2=fmt_id(nn["pulau777"][1]["cosine_similarity"], 4),
            gac1=fmt_id(nn["gacor"][0]["cosine_similarity"], 4),
            gac2=fmt_id(nn["gacor"][1]["cosine_similarity"], 4),
            gac5=fmt_id(nn["gacor"][4]["cosine_similarity"], 4),
            sp1=fmt_id(nn["sport77"][0]["cosine_similarity"], 4),
            sp2=fmt_id(nn["sport77"][1]["cosine_similarity"], 4),
            sp4=fmt_id(nn["sport77"][3]["cosine_similarity"], 4),
        )
    )
    add_figure(
        doc,
        FIGURES_DIR / "eda_semantic_hijacking_2d.png",
        "Gambar 5. Peta Ruang Vektor Semantic Hijacking FastText (UMAP 2D)",
        width_cm=10.8,
    )

    add_sub_heading(doc, "D. Hasil Analisis")
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    add_sub_heading(doc, "1. Evaluasi Matriks Ablasi 2x4 pada 5-Fold *StratifiedGroupKFold* CV", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Seluruh arsitektur mencatat peningkatan bermakna ketika menerima masukan yang telah dinormalisasi "
        "(Tabel 2 dan Gambar 6). IndoBERT *Normalized* meraih skor puncak dengan MCC {ib_n_mcc} dan F1-Positif "
        "{ib_n_f1}, naik +0,0409 MCC dibanding kondisi *Raw* ({ib_r_mcc}). Peningkatan relatif terbesar terjadi "
        "pada TF-IDF SVM dengan kenaikan +0,0519 MCC (dari {svm_r_mcc} ke {svm_n_mcc}) dan FastText-BiLSTM "
        "sebesar +0,0507 MCC (dari {ft_r_mcc} ke {ft_n_mcc}). Secara kritis, TF-IDF SVM dengan normalisasi 4 lapis "
        "(MCC {svm_n_mcc}) melampaui IndoBERT tanpa normalisasi (MCC {ib_r_mcc}) maupun FastText-BiLSTM tanpa "
        "normalisasi (MCC {ft_r_mcc}). Temuan ini menjawab rumusan masalah pertama dan kedua bahwa perbaikan "
        "derau pada tingkat praproses memberi kontribusi lebih menentukan daripada mengganti model ke arsitektur "
        "lebih berat di atas teks mentah.".format(
            ib_n_mcc=fmt_id(float(abl_map[("indobert", "normalized")]["mcc_mean"]), 4),
            ib_n_f1=fmt_id(float(abl_map[("indobert", "normalized")]["f1_pos_mean"]), 4),
            ib_r_mcc=fmt_id(float(abl_map[("indobert", "raw")]["mcc_mean"]), 4),
            svm_r_mcc=fmt_id(float(abl_map[("tfidf_svm", "raw")]["mcc_mean"]), 4),
            svm_n_mcc=fmt_id(float(abl_map[("tfidf_svm", "normalized")]["mcc_mean"]), 4),
            ft_r_mcc=fmt_id(float(abl_map[("fasttext_bilstm", "raw")]["mcc_mean"]), 4),
            ft_n_mcc=fmt_id(float(abl_map[("fasttext_bilstm", "normalized")]["mcc_mean"]), 4),
        ),
        space_after=2.5,
        keep_with_next=True,
    )

    add_caption(
        doc,
        "Tabel 2. Perbandingan Kinerja Eksperimen Ablasi 2x4 pada 5-Fold CV (Mean ± SD)",
        keep_with_next=True,
        space_before=1.0,
        space_after=2.0,
    )
    abl_headers = ["Model", "Varian", "MCC", "F1-Positif", "Precision", "Recall", "PR-AUC", "Delta MCC"]
    abl_table_rows: list[list[str]] = []
    ordered_keys = [
        ("tfidf_svm", "raw"),
        ("tfidf_svm", "normalized"),
        ("tfidf_mlp", "raw"),
        ("tfidf_mlp", "normalized"),
        ("fasttext_bilstm", "raw"),
        ("fasttext_bilstm", "normalized"),
        ("indobert", "raw"),
        ("indobert", "normalized"),
    ]
    for m_key, v_key in ordered_keys:
        row = abl_map[(m_key, v_key)]
        d_mcc = f"+{fmt_id(float(row['delta_mcc']), 4)}" if row["delta_mcc"] else "-"
        abl_table_rows.append(
            [
                MODEL_DISPLAY_NAMES[m_key],
                VARIANT_DISPLAY[v_key],
                f"{fmt_id(float(row['mcc_mean']), 4)} ± {fmt_id(float(row['mcc_std']), 4)}",
                f"{fmt_id(float(row['f1_pos_mean']), 4)} ± {fmt_id(float(row['f1_pos_std']), 4)}",
                fmt_id(float(row["precision_mean"]), 4),
                fmt_id(float(row["recall_mean"]), 4),
                fmt_id(float(row["pr_auc_mean"]), 4),
                d_mcc,
            ]
        )
    add_styled_table(
        doc,
        abl_headers,
        abl_table_rows,
        col_widths_cm=[3.55, 2.20, 2.55, 2.55, 1.85, 1.35, 1.45, 1.60],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.5,
    )
    add_figure(
        doc,
        FIGURES_DIR / "ablation_mcc_f1_comparison.png",
        "Gambar 6. Perbandingan MCC Rata-Rata 5-Fold CV antara Jalur Raw dan Normalisasi 4 Lapis",
        width_cm=10.8,
    )

    add_sub_heading(doc, "2. Analisis Galat (*Error Analysis* FP dan FN)", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Rekapitulasi prediksi *out-of-fold* mencatat penurunan kesalahan total yang konsisten pada semua model "
        "setelah normalisasi. Pada IndoBERT, total galat turun 47,12% dari {ib_r_tot} kasus ({ib_r_fp} FP, "
        "{ib_r_fn} FN) menjadi {ib_n_tot} kasus ({ib_n_fp} FP, {ib_n_fn} FN), didorong penyusutan galat "
        "kategori *false negative terobfuskasi* sebesar 73,68% (dari {ib_r_ofn} menjadi {ib_n_ofn} kasus). "
        "Pada TF-IDF SVM, galat turun dari {sv_r_tot} ({sv_r_fp} FP, {sv_r_fn} FN) menjadi {sv_n_tot} "
        "({sv_n_fp} FP, {sv_n_fn} FN) dengan penurunan *false negative terobfuskasi* dari {sv_r_ofn} menjadi "
        "{sv_n_ofn} kasus. Sisa galat IndoBERT *Normalized* terutama berasal dari *false negative konteks implisit* "
        "({ib_n_imp} kasus promosi tersamar tanpa nama situs eksplisit, seperti komentar testimoni pendek), "
        "*slang hard negative* FP ({ib_n_sl} kasus), dan *negasi anti-judi* FP ({ib_n_neg} kasus kritik "
        "anti-judi yang menyebut nama situs secara langsung).".format(
            ib_r_fp=err_counts[("indobert", "raw", "FP")],
            ib_r_fn=err_counts[("indobert", "raw", "FN")],
            ib_r_tot=err_counts[("indobert", "raw", "FP")] + err_counts[("indobert", "raw", "FN")],
            ib_n_fp=err_counts[("indobert", "normalized", "FP")],
            ib_n_fn=err_counts[("indobert", "normalized", "FN")],
            ib_n_tot=err_counts[("indobert", "normalized", "FP")] + err_counts[("indobert", "normalized", "FN")],
            ib_r_ofn=err_tax[("indobert", "raw", "obfuscated_fn")],
            ib_n_ofn=err_tax[("indobert", "normalized", "obfuscated_fn")],
            sv_r_fp=err_counts[("tfidf_svm", "raw", "FP")],
            sv_r_fn=err_counts[("tfidf_svm", "raw", "FN")],
            sv_r_tot=err_counts[("tfidf_svm", "raw", "FP")] + err_counts[("tfidf_svm", "raw", "FN")],
            sv_n_fp=err_counts[("tfidf_svm", "normalized", "FP")],
            sv_n_fn=err_counts[("tfidf_svm", "normalized", "FN")],
            sv_n_tot=err_counts[("tfidf_svm", "normalized", "FP")] + err_counts[("tfidf_svm", "normalized", "FN")],
            sv_r_ofn=err_tax[("tfidf_svm", "raw", "obfuscated_fn")],
            sv_n_ofn=err_tax[("tfidf_svm", "normalized", "obfuscated_fn")],
            ib_n_imp=err_tax[("indobert", "normalized", "implicit_context_fn")],
            ib_n_sl=err_tax[("indobert", "normalized", "slang_hard_negative")],
            ib_n_neg=err_tax[("indobert", "normalized", "anti_judol_negation")],
        )
    )

    add_sub_heading(doc, "3. Pemodelan Topik LDA dan *Text Clustering* (Subset Positif)", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Eksplorasi LDA pada {n_lda} komentar positif (kosakata {v_lda} kata, profil leksikal) mencapai puncak "
        "*Coherence Score* Cv = {cv_best} pada *K* = {k_best} topik (dibanding *K*=2: {cv2}, *K*=5: {cv5}, dan "
        "*K*=8: {cv8}). Ketujuh topik memetakan lima modus operasional bot (Tabel 3), didominasi modus testimoni "
        "pencairan saldo/deposit (Topik 5 dan 6 sebesar 29,80%) serta promosi angka/togel bertema pujian rutin "
        "(Topik 3 dan 4 sebesar 28,20%). Pada *text clustering* 1.627 komentar positif (Gambar 7), DBSCAN pada "
        "vektor TF-IDF+SVD 50D (eps=0,3, min_samples=10) mencatat *Silhouette Score* {db_sil} dan *Davies-Bouldin "
        "Index* {db_dbi} dengan mengisolasi {db_k} klaster *template botnet* super-padat ({db_core} komentar "
        "identik/kembar) sambil menandai {db_noise} komentar ({db_nr}) bervariasi acak sebagai *noise*. Sebaliknya, "
        "K-Means (*k*=8, *Silhouette* {km_sil}) dan Agglomerative Ward (*k*=8, *Silhouette* {wa_sil}) mempartisi "
        "paksa seluruh ruang sehingga batas klaster cenderung tumpang tindih; pola sejalan terlihat pada vektor "
        "FastText Mean (DBSCAN *Silhouette* {ft_db_sil}, K-Means *k*=5 *Silhouette* {ft_km_sil}).".format(
            n_lda=fmt_int(lda_summary["n_positive_docs"]),
            v_lda=fmt_int(lda_summary["vocab_size"]),
            cv_best=fmt_id(lda_summary["best_coherence_cv"], 4),
            k_best=lda_summary["best_k"],
            cv2=fmt_id(lda_summary["sweep_scores"][0]["coherence_cv"], 4),
            cv5=fmt_id(lda_summary["sweep_scores"][3]["coherence_cv"], 4),
            cv8=fmt_id(lda_summary["sweep_scores"][6]["coherence_cv"], 4),
            db_sil=fmt_id(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["silhouette_score"], 4),
            db_dbi=fmt_id(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["davies_bouldin_score"], 4),
            db_k=clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["n_clusters"],
            db_core=1627 - clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["n_noise"],
            db_noise=fmt_int(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["n_noise"]),
            db_nr=fmt_pct(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["noise_ratio"], is_ratio=True),
            km_sil=fmt_id(clustering["representations"]["tfidf_svd"]["kmeans"]["best"]["silhouette_score"], 4),
            wa_sil=fmt_id(clustering["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]["silhouette_score"], 4),
            ft_db_sil=fmt_id(clustering["representations"]["fasttext_mean"]["dbscan"]["best"]["silhouette_score"], 4),
            ft_km_sil=fmt_id(clustering["representations"]["fasttext_mean"]["kmeans"]["best"]["silhouette_score"], 4),
        ),
        space_after=2.5,
        keep_with_next=True,
    )

    add_caption(
        doc,
        "Tabel 3. Ringkasan 7 Topik Modus Operasional Bot pada Subset Positif Judol (LDA K=7)",
        keep_with_next=True,
        space_before=1.0,
        space_after=2.0,
    )
    lda_headers = ["Topik", "Porsi Dok.", "5 Kata Kunci Dominan", "Interpretasi Modus Operasional"]
    lda_rows: list[list[str]] = []
    for t in lda_topics_csv:
        kw5 = ", ".join([w.strip() for w in t["top_10_keywords"].split(",")[:5]])
        share = fmt_pct(float(t["dominant_doc_share"]), is_ratio=True)
        lda_rows.append(
            [
                f"Topik {t['topic_id']}",
                f"{t['dominant_doc_count']} ({share})",
                kw5,
                t["modus_interpretation"],
            ]
        )
    add_styled_table(
        doc,
        lda_headers,
        lda_rows,
        col_widths_cm=[1.7, 2.7, 6.2, 6.5],
        alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_size_pt=8.5,
    )
    add_figure(
        doc,
        FIGURES_DIR / "clustering_projection.png",
        "Gambar 7. Proyeksi UMAP 2D Perbandingan K-Means, Ward, dan DBSCAN pada Subset Positif",
        width_cm=11.6,
    )

    add_sub_heading(doc, "4. Uji Generalisasi Lintas Platform (*External Test Set* TikTok dan X)", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Evaluasi *zero-shot* tanpa pelatihan ulang pada {n_ext} komentar TikTok dan X (Tabel 4) mengungkap temuan "
        "penting mengenai *domain shift*. TF-IDF SVM *Normalized* mencapai ketahanan *out-of-domain* terbaik "
        "(MCC {svm_ext_mcc}, F1-Positif {svm_ext_f1}, PR-AUC {svm_ext_pr}), mengungguli FastText-BiLSTM "
        "*Normalized* (MCC {ft_ext_mcc}) dan IndoBERT *Normalized* (MCC {ib_ext_mcc}). Meskipun IndoBERT "
        "*Normalized* tetap memiliki presisi paling tinggi ({ib_ext_prec}), *recall* model tersebut turun ke "
        "{ib_ext_rec} akibat pergeseran gaya penulisan pendek dan tautan ringkas khas platform X maupun TikTok. "
        "Sementara itu, seluruh model varian *Raw* runtuh pada data lintas platform (IndoBERT *Raw* MCC hanya "
        "{ib_raw_mcc}), membuktikan normalisasi 4 lapis menjaga konsistensi fitur bahkan di luar domain YouTube.".format(
            n_ext=fmt_int(ext_results["n_evaluated_rows"]),
            svm_ext_mcc=fmt_id(ext_results["results"]["tfidf_svm_normalized"]["metrics"]["mcc"], 4),
            svm_ext_f1=fmt_id(ext_results["results"]["tfidf_svm_normalized"]["metrics"]["f1_pos"], 4),
            svm_ext_pr=fmt_id(ext_results["results"]["tfidf_svm_normalized"]["metrics"]["pr_auc"], 4),
            ft_ext_mcc=fmt_id(ext_results["results"]["fasttext_bilstm_normalized"]["metrics"]["mcc"], 4),
            ib_ext_mcc=fmt_id(ext_results["results"]["indobert_normalized"]["metrics"]["mcc"], 4),
            ib_ext_prec=fmt_id(ext_results["results"]["indobert_normalized"]["metrics"]["precision_pos"], 4),
            ib_ext_rec=fmt_id(ext_results["results"]["indobert_normalized"]["metrics"]["recall_pos"], 4),
            ib_raw_mcc=fmt_id(ext_results["results"]["indobert_raw"]["metrics"]["mcc"], 4),
        ),
        space_after=2.5,
        keep_with_next=True,
    )
    add_caption(
        doc,
        "Tabel 4. Evaluasi Generalisasi Lintas Platform pada 240 Komentar TikTok (n=105) dan X (n=135)",
        keep_with_next=True,
        space_before=1.0,
        space_after=2.0,
    )
    ext_headers = ["Model (Raw vs Normalized)", "MCC Total", "F1-Positif", "Precision", "Recall", "PR-AUC", "MCC TikTok", "MCC X"]
    ext_rows: list[list[str]] = []
    for m_key, v_key in ordered_keys:
        res = ext_results["results"][f"{m_key}_{v_key}"]
        m = res["metrics"]
        pt = res["per_platform"]
        ext_rows.append(
            [
                f"{MODEL_DISPLAY_NAMES[m_key]} ({VARIANT_DISPLAY[v_key]})",
                fmt_id(m["mcc"], 4),
                fmt_id(m["f1_pos"], 4),
                fmt_id(m["precision_pos"], 4),
                fmt_id(m["recall_pos"], 4),
                fmt_id(m["pr_auc"], 4),
                fmt_id(pt["TikTok"]["mcc"], 4),
                fmt_id(pt["X"]["mcc"], 4),
            ]
        )
    add_styled_table(
        doc,
        ext_headers,
        ext_rows,
        col_widths_cm=[5.25, 1.70, 1.70, 1.85, 1.45, 1.60, 1.75, 1.80],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 7,
        font_size_pt=8.5,
    )

    add_sub_heading(doc, "5. Profil Kelayakan Produksi (*Deployment Profiling*)", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Pengukuran dilakukan dalam proses Python terpisah per model pada perangkat CPU Intel 20-thread, RAM "
        "24.280 MB, dan GPU RTX 4060 Laptop 8.187,5 MB (Tabel 5). Pipa Normalisasi 4 Lapis sendiri hanya menambah "
        "biaya rata-rata 0,33 hingga 0,38 ms/komentar. TF-IDF SVM *Normalized* mencatat efisiensi produksi "
        "tertinggi dengan *throughput end-to-end* 1.769,04 komentar/detik, nol ketergantungan GPU VRAM, dan "
        "ukuran artefak hanya 1,45 MB (328 kali lebih ramping dan 10,2 kali lebih cepat daripada IndoBERT yang "
        "berukuran 475,41 MB dengan *throughput* 173,12 komentar/detik serta membutuhkan 615,45 MB VRAM). Dengan "
        "selisih MCC pada YouTube hanya 0,0133 dibanding IndoBERT namun unggul jauh pada generalisasi lintas "
        "platform dan efisiensi CPU, TF-IDF SVM *Normalized* paling siap untuk moderasi *real-time* berskala besar.",
        space_after=2.5,
        keep_with_next=True,
    )
    add_caption(
        doc,
        "Tabel 5. Profil Kelayakan Produksi Varian Normalized (200 Sampel, 20 Warmup)",
        keep_with_next=True,
        space_before=1.0,
        space_after=2.0,
    )
    dep_headers = ["Model (Normalized)", "P50 E2E (ms)", "P95 E2E (ms)", "Throughput (kom/dtk)", "Peak RAM (MB)", "VRAM (MB)", "Artefak (MB)"]
    dep_rows: list[list[str]] = []
    for k in ("tfidf_svm_normalized", "tfidf_mlp_normalized", "fasttext_bilstm_normalized", "indobert_normalized"):
        d = deploy[k]
        dep_rows.append(
            [
                MODEL_DISPLAY_NAMES[d["model"]],
                fmt_id(d["batch_1"]["end_to_end"]["p50_ms"], 2),
                fmt_id(d["batch_1"]["end_to_end"]["p95_ms"], 2),
                fmt_id(d["batch_32"]["end_to_end_throughput_cps"], 2),
                fmt_id(d["resources"]["peak_cpu_ram_mb"], 2),
                fmt_id(d["resources"]["peak_gpu_vram_mb"], 2),
                fmt_id(d["resources"]["disk_artifact_size_mb"], 2),
            ]
        )
    add_styled_table(
        doc,
        dep_headers,
        dep_rows,
        col_widths_cm=[4.5, 2.0, 2.0, 2.7, 2.1, 1.9, 1.9],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 6,
        font_size_pt=8.5,
    )

    # =========================================================================
    # BAB 4 KESIMPULAN DAN SARAN (Starts on New Page)
    # =========================================================================
    add_bab_heading(doc, "BAB 4 Kesimpulan dan Saran", space_before=0.0, space_after=4.0, page_break_before=True)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    add_body_para(
        doc,
        "Menjawab rumusan masalah penelitian, berikut empat kesimpulan utama dari eksperimen pada "
        "49.437 komentar YouTube, 5.000 data *gold standard* (Cohen's Kappa 0,9308), dan 240 komentar "
        "lintas platform:",
        space_after=3.5,
    )
    conclusions = [
        (
            "Pipa Normalisasi Morfologi-Unicode 4 Lapis terbukti meningkatkan kinerja seluruh arsitektur "
            "secara konsisten dengan lonjakan ΔMCC antara +0,0409 (IndoBERT) hingga +0,0519 "
            "(TF-IDF SVM) serta ΔF1 antara +0,0276 hingga +0,0356. Secara mekanistik, pipa ini "
            "menyusutkan kosakata hingga 53,51% (profil leksikal), menekan OOV lintas *fold* hingga 47,23% "
            "(profil neural), dan memangkas laju token [UNK] IndoBERT dari 6,90% menjadi 0,0029%."
        ),
        (
            "Pada evaluasi komparatif 5-Fold *StratifiedGroupKFold* YouTube, Fine-Tuned IndoBERT *Normalized* "
            "menempati peringkat pertama (MCC 0,9539, F1-Positif 0,9687, PR-AUC 0,9917), disusul "
            "TF-IDF SVM *Normalized* (MCC 0,9406, F1 0,9597), FastText-BiLSTM *Normalized* (MCC "
            "0,9291, F1 0,9514), dan TF-IDF MLP *Normalized* (MCC 0,9142, F1 0,9418). "
            "Fakta bahwa TF-IDF SVM *Normalized* melampaui IndoBERT *Raw* (MCC 0,9130) menegaskan bahwa "
            "normalisasi obfuskasi pada tahap praproses lebih menentukan daripada kompleksitas model semata."
        ),
        (
            "Dari sisi kelayakan produksi, TF-IDF SVM *Normalized* memberikan rasio akurasi terhadap biaya "
            "paling efisien untuk moderasi langsung dengan latensi P50 4,13 ms, *throughput* 1.769,04 "
            "komentar/detik pada CPU tanpa GPU VRAM, serta ukuran artefak 1,45 MB. IndoBERT "
            "*Normalized* meraih akurasi tertinggi pada YouTube namun memerlukan 615,45 MB VRAM, "
            "artefak 475,41 MB, dan *throughput* 173,12 komentar/detik."
        ),
        (
            "Analisis hilir menunjukkan LDA (*K*=7, Cv = 0,4596) memetakan tujuh topik promosi bot yang "
            "berpusat pada testimoni pencairan saldo (29,80%) dan promosi togel (28,20%), sedangkan DBSCAN "
            "mengisolasi 6 klaster *template botnet* super-padat (*Silhouette* 0,8523). Pada uji *zero-shot* "
            "TikTok dan X, TF-IDF SVM *Normalized* paling tangguh (MCC 0,7943, PR-AUC 0,9671) "
            "dibanding IndoBERT *Normalized* (MCC 0,6184)."
        ),
    ]
    for i, c in enumerate(conclusions, 1):
        add_numbered_item(doc, f"{i}.", c, space_after=3.5)

    add_body_para(
        doc,
        "Untuk pengembangan lanjutan, sistem moderasi disarankan memakai arsitektur bertingkat "
        "(*cascade routing*) dengan TF-IDF SVM *Normalized* sebagai penyaring utama di CPU dan hanya "
        "meneruskan kasus ambigu (probabilitas 0,35 ≤ p ≤ 0,65) ke IndoBERT *Normalized*. Selain itu, "
        "perluasan sampel latih beranotasi dari TikTok dan X bersama *active learning* diperlukan untuk "
        "meningkatkan *recall* lintas platform, disertai pemodelan konteks negasi agar komentar edukasi "
        "anti-judol tidak memicu *false positive*.",
        space_after=4.0,
    )

    # =========================================================================
    # DAFTAR PUSTAKA (Starts on New Page; APA 7 italics; 100% 1-to-1 sync)
    # =========================================================================
    add_bab_heading(doc, "Daftar Pustaka", space_before=0.0, space_after=4.0, page_break_before=True)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    sorted_refs = sorted(valid_refs, key=lambda r: r["corrected_apa_citation"])
    for ref in sorted_refs:
        apa_italic_str = format_apa7_italics(ref)
        add_body_para(
            doc,
            apa_italic_str,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            space_after=3.5,
            size_pt=10.5,
            left_indent_cm=0.8,
            hanging_cm=0.8,
        )
    add_body_para(
        doc,
        f"Tim Peneliti Pemrosesan Teks Kelas 2025B. (2026). *Dataset Komentar YouTube Obfuskasi Judi Online dan Kode Eksperimen* [Repositori GitHub]. {DATASET_GITHUB_URL}",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=4.0,
        size_pt=10.5,
        left_indent_cm=0.8,
        hanging_cm=0.8,
    )

    # =========================================================================
    # LAMPIRAN (Starts on New Page)
    # =========================================================================
    add_bab_heading(doc, "Lampiran", space_before=0.0, space_after=4.0, page_break_before=True)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)

    add_sub_heading(doc, "Lampiran 1. Sampel Verbatim Transformasi Pipa Normalisasi 4 Lapis", space_before=3.0, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        "Tabel berikut menampilkan keluaran aktual fungsi normalize_4layer pada sampel nyata dari korpus.",
        space_after=2.5,
        keep_with_next=True,
    )
    verbatim_samples = [
        ("Unicode + Leetspeak", "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ bikin betah"),
        ("Homoglif Yunani + Camel", "Gacir? Udah pasti di ρüℓAυ777."),
        ("Homoglif Sirilik + Spasi", "de po 50, jadi 5 juta di 𝘼𝐸ЯО88"),
        ("Unicode + Spasi + Leet", "05:35 ⚡️Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ ⚡️ tempat ngadu nasib wkwkw"),
        ("Combining Marks (U+035F)", "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟ gacir bosku"),
        ("Hard Negative Whitelist", "Nonton highlights Sport77 bareng temen, skor 2-1"),
    ]
    sample_rows: list[list[str]] = []
    for label_type, raw_txt in verbatim_samples:
        n_res = normalize_4layer(raw_txt, profile="neural", return_meta=False)
        l_res = normalize_4layer(raw_txt, profile="lexical", return_meta=False)
        sample_rows.append([label_type, raw_txt, str(n_res), str(l_res)])

    add_styled_table(
        doc,
        ["Tipe Kasus", "Teks Mentah (Raw)", "Hasil Profil Neural", "Hasil Profil Lexical"],
        sample_rows,
        col_widths_cm=[3.2, 5.2, 4.5, 4.2],
        font_size_pt=8.5,
    )

    specs = deploy["indobert_normalized"]["machine_specs"]
    add_sub_heading(doc, "Lampiran 2. Spesifikasi Lingkungan, Hyperparameter, dan Matriks Konfusi OOF (Normalized)", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        f"Pengukuran dijalankan dengan SEED = 42 pada {specs['os']} ({specs['cpu_count']} *logical cores*, "
        f"RAM {fmt_id(specs['system_ram_total_mb'], 0)} MB, GPU {specs['gpu_name']} "
        f"{fmt_id(specs['gpu_total_vram_mb'], 0)} MB VRAM, PyTorch {specs['torch_version']}).",
        space_after=2.5,
        keep_with_next=True,
    )
    lamp2_headers = ["Model (Normalized)", "Hyperparameter Utama", "TN", "FP", "FN", "TP"]
    lamp2_rows = [
        [
            "TF-IDF + Linear SVM",
            "Word 1-2 + Char 3-5 (25.000 fitur), C=1,0 (per-fold 1,0/2,0), balanced",
            fmt_int(eval_svm_norm["oof_overall"]["confusion_matrix"][0][0]),
            fmt_int(eval_svm_norm["oof_overall"]["confusion_matrix"][0][1]),
            fmt_int(eval_svm_norm["oof_overall"]["confusion_matrix"][1][0]),
            fmt_int(eval_svm_norm["oof_overall"]["confusion_matrix"][1][1]),
        ],
        [
            "TF-IDF + MLP",
            "Hidden [256, 128], Dropout 0,3, lr=1e-3, weight_decay=1e-4",
            fmt_int(eval_mlp_norm["oof_overall"]["confusion_matrix"][0][0]),
            fmt_int(eval_mlp_norm["oof_overall"]["confusion_matrix"][0][1]),
            fmt_int(eval_mlp_norm["oof_overall"]["confusion_matrix"][1][0]),
            fmt_int(eval_mlp_norm["oof_overall"]["confusion_matrix"][1][1]),
        ],
        [
            "FastText + Bi-LSTM",
            "FastText d=200 (skip-gram 3-5), 2-layer Bi-LSTM h=128, max_len=96",
            fmt_int(eval_ft_norm["oof_overall"]["confusion_matrix"][0][0]),
            fmt_int(eval_ft_norm["oof_overall"]["confusion_matrix"][0][1]),
            fmt_int(eval_ft_norm["oof_overall"]["confusion_matrix"][1][0]),
            fmt_int(eval_ft_norm["oof_overall"]["confusion_matrix"][1][1]),
        ],
        [
            "Fine-Tuned IndoBERT",
            "indobert-base-p1, max_len=128, lr=2e-5, batch=16, epochs=4, weighted CE",
            fmt_int(eval_indobert_norm["oof_overall"]["confusion_matrix"][0][0]),
            fmt_int(eval_indobert_norm["oof_overall"]["confusion_matrix"][0][1]),
            fmt_int(eval_indobert_norm["oof_overall"]["confusion_matrix"][1][0]),
            fmt_int(eval_indobert_norm["oof_overall"]["confusion_matrix"][1][1]),
        ],
    ]
    add_styled_table(
        doc,
        lamp2_headers,
        lamp2_rows,
        col_widths_cm=[3.8, 7.7, 1.4, 1.4, 1.4, 1.4],
        alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * 4,
        font_size_pt=8.5,
    )

    add_sub_heading(doc, "Lampiran 3. Tautan Kode Analisis dan Reproduksibilitas", space_before=4.5, space_after=2.0)
    allowed_full_bold_indices.add(len(doc.paragraphs) - 1)
    add_body_para(
        doc,
        f"Seluruh skrip modular (src/01 s.d. src/09), 91 unit test otomatis (tests/test_normalization_pipeline.py), "
        f"prototipe moderasi (app/demo_moderator.py), serta Master Notebook terpadu "
        f"(notebooks/Main_Pipeline_Pemteks_Judol.ipynb) tersedia pada repositori resmi: {DATASET_GITHUB_URL}",
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=2.0,
    )

    # =========================================================================
    # PROGRAMMATIC VERIFICATION & ASSERTIONS
    # =========================================================================
    all_para_texts = [p.text for p in doc.paragraphs]
    all_cell_texts = [c.text for t in doc.tables for row in t.rows for c in row.cells]
    combined_text = "\n".join(all_para_texts + all_cell_texts)

    # 1. Zero stray markdown markers & zero em-dash check
    assert "*" not in combined_text, "Found stray '*' markdown marker in rendered text!"
    assert "`" not in combined_text, "Found stray '`' markdown marker in rendered text!"
    em_dash_count = combined_text.count("\u2014")
    assert em_dash_count == 0, f"Found {em_dash_count} forbidden em-dash characters!"

    # 2. Zero bold runs in regular body paragraphs & table data rows
    bold_violations: list[str] = []
    for idx, p in enumerate(doc.paragraphs):
        if idx in allowed_full_bold_indices:
            continue
        if idx == keyword_para_index:
            if not p.runs or p.runs[0].text.strip() != "Kata kunci:" or not p.runs[0].bold:
                bold_violations.append(f"P{idx} keyword label mismatch")
            if any(r.bold for r in p.runs[1:]):
                bold_violations.append(f"P{idx} keyword terms unexpectedly bold")
            continue
        if any(r.bold for r in p.runs):
            bold_violations.append(f"P{idx}: {p.text[:80]!r}")
    for t_idx, tbl in enumerate(doc.tables):
        for r_idx, row in enumerate(tbl.rows):
            if r_idx == 0:
                continue
            for cell in row.cells:
                for p in cell.paragraphs:
                    if any(r.bold for r in p.runs):
                        bold_violations.append(f"Table {t_idx} row {r_idx}: {p.text[:60]!r}")
    assert not bold_violations, f"Forbidden bold runs found: {bold_violations}"

    # 3. Zero raw snake_case obfuscation/error identifiers in prose
    for snake in FORBIDDEN_PROSE_SNAKE_CASE:
        assert snake not in combined_text, f"Found forbidden snake_case identifier in prose: {snake}"

    # 4. Zero AI slop words
    for pat in FORBIDDEN_SLOP_PATTERNS:
        hits = re.findall(pat, combined_text, flags=re.IGNORECASE)
        assert not hits, f"Found forbidden AI slop pattern {pat!r}: {hits}"

    # 5. Zero template dummy citations
    for dummy in FORBIDDEN_TEMPLATE_NAMES:
        assert dummy not in combined_text, f"Found forbidden template placeholder citation: {dummy}"

    # 6. Word count checks: Abstrak <= 250 words; BAB 1 <= 1000 words
    abstrak_words = len(re.findall(r"\S+", abstrak_text.replace("*", "")))
    assert abstrak_words <= 250, f"Abstrak too long: {abstrak_words} words (max 250)"

    bab1_full_text = " ".join(
        ["BAB 1 Pendahuluan"]
        + bab1_paras
        + [rumusan_lead]
        + [f"{i}. {x}" for i, x in enumerate(rumusan_items, 1)]
        + [tujuan_lead]
        + [f"{i}. {x}" for i, x in enumerate(tujuan_items, 1)]
    ).replace("*", "")
    bab1_words = len(re.findall(r"\S+", bab1_full_text))
    assert bab1_words <= 1000, f"BAB 1 too long: {bab1_words} words (max 1000)"

    # 7. 1-to-1 sync check between in-text citations (BAB 1..4) and Daftar Pustaka (valid_refs)
    idx_bab1 = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "BAB 1 Pendahuluan")
    idx_dp = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Daftar Pustaka")
    body_text_for_cites = "\n".join(p.text for p in doc.paragraphs[idx_bab1:idx_dp])

    cited_keys: set[str] = set()
    for m in re.finditer(r"([A-Z][A-Za-z\-]+ et al\.),?\s*\(?(\d{4})\)?", body_text_for_cites):
        cited_keys.add(f"{m.group(1)}, {m.group(2)}")
    for grp in re.findall(r"\(([^()]*\d{4}[^()]*)\)", body_text_for_cites):
        for part in grp.split(";"):
            m2 = re.search(r"([A-Z][A-Za-z\-]+ et al\.),\s*(\d{4})", part.strip())
            if m2:
                cited_keys.add(f"{m2.group(1)}, {m2.group(2)}")

    expected_keys = {r["citation_key"] for r in valid_refs}
    missing_in_text = expected_keys - cited_keys
    extra_in_text = cited_keys - expected_keys
    assert not missing_in_text, f"Valid references missing in-text citation: {missing_in_text}"
    assert not extra_in_text, f"Unknown/invalid in-text citations found: {extra_in_text}"

    # 8. Save DOCX
    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))

    pdf_pages = None
    chapter_pages: dict[str, int] = {}
    if export_pdf:
        env = os.environ.copy()
        env["WORD_SRC"] = str(OUTPUT_DOCX.resolve())
        env["WORD_DST"] = str(OUTPUT_PDF.resolve())
        ps_cmd = (
            "$src=$env:WORD_SRC; "
            "$dst=$env:WORD_DST; "
            "$w=New-Object -ComObject Word.Application; "
            "$w.Visible=$false; "
            "try { "
            "  $d=$w.Documents.Open($src); "
            "  foreach ($s in $d.Sections) { "
            "    $s.Headers.Item(1).Range.Fields.Update() | Out-Null; "
            "    $s.Footers.Item(1).Range.Fields.Update() | Out-Null; "
            "  }; "
            "  $d.Fields.Update() | Out-Null; "
            "  $d.ExportAsFixedFormat($dst, 17); "
            "} finally { "
            "  if ($null -ne $d) { $d.Close([ref]0) }; "
            "  $w.Quit(); "
            "}"
        )
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps_cmd],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        if proc.stderr.strip():
            print("Word COM stderr:", proc.stderr.strip())
        import fitz

        chapter_targets = [
            "Abstrak",
            "BAB 1 Pendahuluan",
            "BAB 2 Metodologi Penelitian",
            "BAB 3 Hasil dan Pembahasan",
            "BAB 4 Kesimpulan dan Saran",
            "Daftar Pustaka",
            "Lampiran",
        ]
        with fitz.open(str(OUTPUT_PDF)) as pdf:
            pdf_pages = len(pdf)
            for p_idx in range(pdf_pages):
                first_lines = [ln.strip() for ln in pdf[p_idx].get_text("text").splitlines() if ln.strip()]
                page_txt = pdf[p_idx].get_text("text")
                for ch in chapter_targets:
                    if ch not in chapter_pages and (
                        (first_lines and first_lines[0] == ch) or ch in page_txt
                    ):
                        chapter_pages[ch] = p_idx + 1
        assert pdf_pages <= 15, f"PDF page count {pdf_pages} exceeds 15-page limit!"

    summary = {
        "docx_path": str(OUTPUT_DOCX),
        "pdf_path": str(OUTPUT_PDF) if export_pdf else None,
        "pdf_pages": pdf_pages,
        "chapter_pages": chapter_pages,
        "abstrak_words": abstrak_words,
        "bab1_words": bab1_words,
        "valid_refs_count": len(valid_refs),
        "cited_keys_sorted": sorted(cited_keys),
        "em_dash_count": em_dash_count,
        "bold_violations": bold_violations,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build final report DOCX and optionally export PDF.")
    parser.add_argument("--export-pdf", action="store_true", help="Export DOCX to PDF via MS Word COM.")
    args = parser.parse_args()
    build_report_docx(export_pdf=args.export_pdf)


if __name__ == "__main__":
    main()
