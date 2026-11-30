"""
Générateur du Rapport Technique Complet et Guide de Soutenance — EduCast AI.
Produit : EduCast_AI_Rapport_Technique_Complet.pdf (A4, polices Unicode Segoe UI / Consolas,
diagrammes vectoriels natifs ReportLab, pagination X/N, tableaux formatés et 20 Q&R Jury).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Sequence

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Chemins & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PDF = PROJECT_ROOT / "EduCast_AI_Rapport_Technique_Complet.pdf"

FONT_REGULAR = "SegoeUI"
FONT_BOLD = "SegoeUI-Bold"
FONT_ITALIC = "SegoeUI-Italic"
FONT_BOLD_ITALIC = "SegoeUI-BoldItalic"
FONT_MONO = "Consolas"
FONT_MONO_BOLD = "Consolas-Bold"

NAVY = colors.HexColor("#0F172A")
NAVY_MID = colors.HexColor("#1E293B")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
BG_SOFT = colors.HexColor("#F8FAFC")
BG_CARD = colors.HexColor("#F1F5F9")

TEAL = colors.HexColor("#0D9488")
TEAL_DARK = colors.HexColor("#115E59")
TEAL_BG = colors.HexColor("#F0FDFA")

AMBER = colors.HexColor("#D97706")
AMBER_BRIGHT = colors.HexColor("#F59E0B")
AMBER_BG = colors.HexColor("#FFFBEB")

RED = colors.HexColor("#BE123C")
RED_BG = colors.HexColor("#FFF1F2")

GREEN = colors.HexColor("#047857")
GREEN_BG = colors.HexColor("#ECFDF5")

INDIGO = colors.HexColor("#4338CA")
INDIGO_BG = colors.HexColor("#EEF2FF")


def register_fonts() -> None:
    fonts_dir = Path(r"C:\Windows\Fonts")
    pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(fonts_dir / "segoeui.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(fonts_dir / "segoeuib.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_ITALIC, str(fonts_dir / "segoeuii.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD_ITALIC, str(fonts_dir / "segoeuiz.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_MONO, str(fonts_dir / "consola.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_MONO_BOLD, str(fonts_dir / "consolab.ttf")))

    registerFontFamily(
        FONT_REGULAR,
        normal=FONT_REGULAR,
        bold=FONT_BOLD,
        italic=FONT_ITALIC,
        boldItalic=FONT_BOLD_ITALIC,
    )
    registerFontFamily(
        FONT_MONO,
        normal=FONT_MONO,
        bold=FONT_MONO_BOLD,
        italic=FONT_MONO,
        boldItalic=FONT_MONO_BOLD,
    )


# ---------------------------------------------------------------------------
# Canvas deux passes (Numérotation exacte Page X / N + En-tête / Pied de page)
# ---------------------------------------------------------------------------
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_page_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_page_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        if page_num == 1:
            return
        w, h = A4
        left = 17 * mm
        right = w - 17 * mm

        self.saveState()
        # Running header
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.6)
        self.line(left, h - 14.5 * mm, right, h - 14.5 * mm)
        self.setFont(FONT_BOLD, 8)
        self.setFillColor(TEAL_DARK)
        self.drawString(left, h - 12 * mm, "EduCast AI")
        self.setFont(FONT_REGULAR, 8)
        self.setFillColor(MUTED)
        self.drawString(left + 48, h - 12 * mm, "  |  Rapport Technique d'Architecture & Guide de Soutenance")
        self.drawRightString(right, h - 12 * mm, "Pipeline Multimodal 6 Etapes")

        # Running footer
        self.line(left, 13.5 * mm, right, 13.5 * mm)
        self.setFont(FONT_REGULAR, 7.8)
        self.setFillColor(MUTED)
        self.drawString(left, 9.2 * mm, "100 % Local-First (Ollama GPU)  •  Audio Natif Gemma 4 E2B (Sans Whisper)  •  Stage 16-Bit GBA")
        self.setFont(FONT_BOLD, 8)
        self.setFillColor(NAVY_MID)
        self.drawRightString(right, 9.2 * mm, f"Page {page_num} / {total_pages}")
        self.restoreState()


def _on_cover_page(c: canvas.Canvas, doc) -> None:
    w, h = A4
    c.saveState()
    # Dark Navy Banner at top of Cover
    banner_h = 84 * mm
    c.setFillColor(NAVY)
    c.rect(0, h - banner_h, w, banner_h, fill=1, stroke=0)
    # Accent strips
    c.setFillColor(TEAL)
    c.rect(0, h - banner_h, w, 3.2, fill=1, stroke=0)
    c.setFillColor(AMBER_BRIGHT)
    c.rect(17 * mm, h - 18 * mm, 28, 3.5, fill=1, stroke=0)

    # Decorative geometric pixel-art grid accent on right of banner
    for row in range(6):
        for col in range(6):
            if (row + col) % 2 == 0:
                c.setFillColor(TEAL if row < 3 else NAVY_MID)
                c.rect(w - 48 * mm + col * 5 * mm, h - 42 * mm + row * 5 * mm, 4 * mm, 4 * mm, fill=1, stroke=0)

    c.restoreState()


def _on_body_page(c: canvas.Canvas, doc) -> None:
    pass


# ---------------------------------------------------------------------------
# Styles Typographiques
# ---------------------------------------------------------------------------
def build_styles() -> dict[str, ParagraphStyle]:
    return {
        "cover_kicker": ParagraphStyle(
            "cover_kicker",
            fontName=FONT_MONO_BOLD,
            fontSize=9,
            leading=12,
            textColor=AMBER_BRIGHT,
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "cover_title",
            fontName=FONT_BOLD,
            fontSize=24,
            leading=30,
            textColor=colors.white,
            spaceAfter=8,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle",
            fontName=FONT_REGULAR,
            fontSize=11.2,
            leading=15.5,
            textColor=colors.HexColor("#CBD5E1"),
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName=FONT_BOLD,
            fontSize=15.5,
            leading=20,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName=FONT_BOLD,
            fontSize=11.8,
            leading=15.5,
            textColor=TEAL_DARK,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "h3",
            fontName=FONT_BOLD,
            fontSize=10.2,
            leading=13.5,
            textColor=NAVY_MID,
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            fontName=FONT_REGULAR,
            fontSize=9.3,
            leading=13.5,
            textColor=SLATE,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            fontName=FONT_REGULAR,
            fontSize=9.1,
            leading=13.2,
            textColor=SLATE,
            leftIndent=12,
            firstLineIndent=-8,
            spaceAfter=3.2,
        ),
        "caption": ParagraphStyle(
            "caption",
            fontName=FONT_ITALIC,
            fontSize=8.3,
            leading=11.5,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "th": ParagraphStyle(
            "th",
            fontName=FONT_BOLD,
            fontSize=8.3,
            leading=10.8,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "td": ParagraphStyle(
            "td",
            fontName=FONT_REGULAR,
            fontSize=8.1,
            leading=11.0,
            textColor=SLATE,
            alignment=TA_LEFT,
        ),
        "td_mono": ParagraphStyle(
            "td_mono",
            fontName=FONT_MONO,
            fontSize=7.4,
            leading=10.2,
            textColor=NAVY_MID,
            alignment=TA_LEFT,
        ),
        "code": ParagraphStyle(
            "code",
            fontName=FONT_MONO,
            fontSize=7.6,
            leading=10.3,
            textColor=NAVY,
            leftIndent=6,
            rightIndent=6,
        ),
        "formula": ParagraphStyle(
            "formula",
            fontName=FONT_MONO_BOLD,
            fontSize=8.7,
            leading=12.2,
            textColor=NAVY,
            alignment=TA_LEFT,
        ),
        "callout_title": ParagraphStyle(
            "callout_title",
            fontName=FONT_BOLD,
            fontSize=9.3,
            leading=12.5,
            textColor=NAVY,
            spaceAfter=2,
        ),
        "callout_body": ParagraphStyle(
            "callout_body",
            fontName=FONT_REGULAR,
            fontSize=8.8,
            leading=12.5,
            textColor=SLATE,
        ),
        "qa_q": ParagraphStyle(
            "qa_q",
            fontName=FONT_BOLD,
            fontSize=9.4,
            leading=12.8,
            textColor=NAVY,
            spaceAfter=3,
        ),
        "qa_a": ParagraphStyle(
            "qa_a",
            fontName=FONT_REGULAR,
            fontSize=8.8,
            leading=12.4,
            textColor=SLATE,
            spaceAfter=2,
        ),
        "qa_tip": ParagraphStyle(
            "qa_tip",
            fontName=FONT_ITALIC,
            fontSize=8.3,
            leading=11.4,
            textColor=TEAL_DARK,
        ),
    }


ST = None  # initialized after font registration


# ---------------------------------------------------------------------------
# Helpers Visuels (En-têtes de chapitre, Encadrés, Formules, Tableaux, Q&R)
# ---------------------------------------------------------------------------
def esc(text: str) -> str:
    """Echappe les esperluettes brutes pour eviter toute fuite 'R&D;' dans ReportLab XML."""
    return re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", text)


def chapter_heading(num: str, title: str, first_item=None) -> List:
    badge_tbl = Table(
        [[
            Paragraph(f"<font color='#FFFFFF'><b>CHAPITRE {num}</b></font>", ParagraphStyle("chb", fontName=FONT_MONO_BOLD, fontSize=8, leading=10, textColor=colors.white)),
            Paragraph(f"<b>{esc(title)}</b>", ParagraphStyle("cht", fontName=FONT_BOLD, fontSize=14.0, leading=17.5, textColor=NAVY)),
        ]],
        colWidths=[76, 423],
    )
    badge_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), TEAL_DARK),
        ("BACKGROUND", (1, 0), (1, 0), BG_CARD),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -1), 1.5, TEAL),
    ]))
    badge_tbl.keepWithNext = True
    out: List = [CondPageBreak(55 * mm), Spacer(1, 4), badge_tbl, Spacer(1, 6)]
    if first_item is not None:
        out.append(first_item)
    return out


def para(text: str, style_name: str = "body") -> Paragraph:
    return Paragraph(esc(text), ST[style_name])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"<font color='#0D9488'><b>•</b></font>  {esc(text)}", ST["bullet"])


def callout_box(title: str, paragraphs: Sequence[str], accent=TEAL, bg=TEAL_BG) -> Table:
    content = [Paragraph(esc(title), ST["callout_title"])]
    for p in paragraphs:
        content.append(Paragraph(esc(p), ST["callout_body"]))
    t = Table([[content]], colWidths=[499])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, accent),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return KeepTogether([t, Spacer(1, 6)])


def formula_card(label: str, equation: str, explanation: str) -> Table:
    inner = [
        Paragraph(f"<b>{esc(label)}</b>", ST["callout_title"]),
        Paragraph(esc(equation), ST["formula"]),
        Spacer(1, 2),
        Paragraph(esc(explanation), ST["callout_body"]),
    ]
    t = Table([[inner]], colWidths=[499])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, AMBER),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#FDE68A")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return KeepTogether([t, Spacer(1, 5)])


def make_table(headers: List[str], rows: List[List[str]], col_widths: List[float], mono_cols: Iterable[int] = ()) -> Table:
    mono_set = set(mono_cols)
    data = [[Paragraph(esc(h), ST["th"]) for h in headers]]
    for r in rows:
        data.append([
            Paragraph(esc(cell), ST["td_mono"] if idx in mono_set else ST["td"])
            for idx, cell in enumerate(r)
        ])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_SOFT]),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def qa_card(idx: int, question: str, answer: str, tip: str) -> Table:
    inner = [
        Paragraph(f"<font color='#0D9488'><b>Q{idx}.</b></font> {esc(question)}", ST["qa_q"]),
        Paragraph(f"<b>Reponse type :</b> {esc(answer)}", ST["qa_a"]),
        Paragraph(f"<b>Point cle jury :</b> {esc(tip)}", ST["qa_tip"]),
    ]
    t = Table([[inner]], colWidths=[499])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_SOFT if idx % 2 == 1 else colors.white),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, NAVY if idx % 2 == 1 else TEAL),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]))
    return KeepTogether([t, Spacer(1, 5)])


# ---------------------------------------------------------------------------
# Diagrammes Vectoriels Natifs (ReportLab Drawing)
# ---------------------------------------------------------------------------
def _draw_arrow_h(d: Drawing, x1: float, x2: float, y: float, color=NAVY_MID) -> None:
    d.add(Line(x1, y, x2 - 4, y, strokeColor=color, strokeWidth=1.3))
    d.add(Polygon([x2, y, x2 - 6, y + 3.2, x2 - 6, y - 3.2], fillColor=color, strokeColor=color))


def _draw_arrow_v(d: Drawing, x: float, y1: float, y2: float, color=NAVY_MID) -> None:
    d.add(Line(x, y1, x, y2 + 4 if y2 < y1 else y2 - 4, strokeColor=color, strokeWidth=1.3))
    if y2 < y1:
        d.add(Polygon([x, y2, x - 3.2, y2 + 6, x + 3.2, y2 + 6], fillColor=color, strokeColor=color))
    else:
        d.add(Polygon([x, y2, x - 3.2, y2 - 6, x + 3.2, y2 - 6], fillColor=color, strokeColor=color))


def _box_with_lines(
    d: Drawing,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    lines: List[str],
    fill,
    header_fill,
    border_col,
    title_size: float = 7.4,
    body_size: float = 6.5,
) -> None:
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=border_col, strokeWidth=1.0))
    hh = 16
    d.add(Rect(x, y + h - hh, w, hh, rx=3, ry=3, fillColor=header_fill, strokeColor=border_col, strokeWidth=0.7))
    d.add(String(x + 6, y + h - 11.5, header, fontName=FONT_BOLD, fontSize=title_size, fillColor=colors.white))
    cur_y = y + h - hh - 10.5
    step = body_size + 2.8
    for ln in lines:
        d.add(String(x + 6, cur_y, ln, fontName=FONT_REGULAR, fontSize=body_size, fillColor=NAVY_MID))
        cur_y -= step


def draw_global_architecture() -> Drawing:
    """Figure 1: Pipeline 6 Etapes + Voice RAG + Moteur GBA (495 x 292 pt)."""
    d = Drawing(495, 292)
    d.add(Rect(0, 0, 495, 292, rx=6, ry=6, fillColor=BG_SOFT, strokeColor=BORDER, strokeWidth=0.7))
    d.add(String(10, 276, "ARCHITECTURE GLOBALE EDUCAST AI : PIPELINE 6 ETAPES + VOICE RAG NATIF", fontName=FONT_BOLD, fontSize=8.6, fillColor=NAVY))

    # Tier 1: Inputs -> Stage 1 -> Stage 2 -> Stage 3
    y1, h1 = 168, 98
    _box_with_lines(d, 8, y1, 80, h1, "SOURCES", [
        "PDF, PPTX, DOCX",
        "Notes TXT / MD",
        "Images / Schemas",
        "Audio (WAV/MP3)",
        "Video (MP4/MKV)",
        "+ Pointeurs stricts",
    ], colors.white, SLATE, BORDER)
    _draw_arrow_h(d, 88, 102, y1 + h1 / 2)

    _box_with_lines(d, 100, y1, 126, h1, "STAGE 1 : PERCEPTION", [
        "PyMuPDF / PPTX / DOCX",
        "OpenCV Keyframes HSV",
        "RapidOCR + Qwen2.5-VL",
        "Gemma 4 E2B (USM Conf.)",
        "Audio brut sans Whisper",
        "+ Diarisation KMeans",
    ], TEAL_BG, TEAL_DARK, TEAL, body_size=6.2)
    _draw_arrow_h(d, 226, 238, y1 + h1 / 2)

    _box_with_lines(d, 238, y1, 126, h1, "STAGE 2 : FUSION (R&D)", [
        "Embeddings BGE-M3",
        "Alignement Hybride A_ij",
        "Agglom. + Richesse R(u)",
        "mDeBERTa-XNLI (Conflits)",
        "PageRank + Emphasis",
        "=> Clusters deduplies",
    ], AMBER_BG, AMBER, AMBER, body_size=6.2)
    _draw_arrow_h(d, 364, 378, y1 + h1 / 2)

    _box_with_lines(d, 378, y1, 109, h1, "STAGE 3 : KG (DAG)", [
        "Extraction Qwen 2.5 3B",
        "Definitions + LaTeX",
        "Cassage cycles NetworkX",
        "Tri Topologique DAG",
        "Indexation ChromaDB",
        "+ Cache SQLite cours",
    ], INDIGO_BG, INDIGO, INDIGO)

    # Connector Stage 3 -> Stage 4 (clean routed elbow)
    d.add(Line(432, y1, 432, 154, strokeColor=NAVY_MID, strokeWidth=1.2))
    d.add(Line(432, 154, 78, 154, strokeColor=NAVY_MID, strokeWidth=1.2))
    _draw_arrow_v(d, 78, 154, 140, color=NAVY_MID)

    # Tier 2: Stage 4 -> Stage 5 -> Stage 6
    y2, h2 = 42, 98
    _box_with_lines(d, 8, y2, 146, h2, "STAGE 4 : AGENTS & CRITIC (R&D)", [
        "Planner DAG (budget 145 mots/min)",
        "Writer Qwen 2.5 3B (FR/EN/AR)",
        "Critic Hybride: NLI + BGE-M3 + Symb.",
        "G(t) = 0.60 mean + 0.40 min",
        "Boucle Auto-Correction (<= 2 essais)",
        "Verification stricte anti-hallucination",
    ], AMBER_BG, AMBER, AMBER)
    _draw_arrow_h(d, 154, 170, y2 + h2 / 2)

    _box_with_lines(d, 170, y2, 134, h2, "STAGE 5 : SYNTHESE TTS", [
        "Edge-TTS Neural EN/FR/AR",
        "4 flux paralleles (asyncio)",
        "Prosodie par emotion",
        "Nettoyage SSML / LaTeX",
        "Mesure MP3 exacte (Mutagen)",
        "Repli 3 niveaux sans echec",
    ], TEAL_BG, TEAL_DARK, TEAL)
    _draw_arrow_h(d, 304, 320, y2 + h2 / 2)

    _box_with_lines(d, 320, y2, 167, h2, "STAGE 6 : SYNC & MULTIMODAL RAG", [
        "Manifeste JSON horodate + Metriques",
        "Canvas GBA 240x160 (Lip-Sync RMS)",
        "Source Drawer (PDF/Slide/Keyframe)",
        "Ask the Podcast : Texte (Qwen 2.5)",
        "+ Voix Native (Gemma 4 E2B Conformer)",
        "+ Reponse parlee Tuteur + Evaluation",
    ], colors.white, NAVY, NAVY_MID)

    # Legend bar at bottom
    d.add(Rect(10, 10, 12, 10, fillColor=TEAL_DARK, strokeColor=TEAL_DARK))
    d.add(String(26, 12, "Modeles Pre-entraines / TTS", fontName=FONT_REGULAR, fontSize=7, fillColor=SLATE))
    d.add(Rect(160, 10, 12, 10, fillColor=AMBER, strokeColor=AMBER))
    d.add(String(176, 12, "Contributions R&D Originales", fontName=FONT_BOLD, fontSize=7, fillColor=NAVY))
    d.add(Rect(320, 10, 12, 10, fillColor=NAVY, strokeColor=NAVY))
    d.add(String(336, 12, "Orchestration, BDD, Canvas GBA & RAG", fontName=FONT_REGULAR, fontSize=7, fillColor=SLATE))
    return d


def draw_voice_vs_whisper() -> Drawing:
    """Figure 2: Comparatif Cascade Whisper (Rejetee) vs Voix Native Gemma 4 E2B (495 x 228 pt)."""
    d = Drawing(495, 228)
    d.add(Rect(0, 0, 495, 228, rx=6, ry=6, fillColor=BG_SOFT, strokeColor=BORDER, strokeWidth=0.7))

    # Lane 1: Rejected Whisper Cascade
    d.add(Rect(8, 130, 479, 88, rx=5, ry=5, fillColor=RED_BG, strokeColor=RED, strokeWidth=0.9))
    d.add(String(18, 203, "APPROCHE CLASSIQUE REJETEE : CASCADE STT WHISPER (NON-MULTIMODALE)", fontName=FONT_BOLD, fontSize=7.8, fillColor=RED))

    _box_with_lines(d, 16, 140, 88, 52, "1. Audio Etudiant", [
        "Micro ou fichier",
        "Signal acoustique",
        "riche (prosodie, ton)",
    ], colors.white, SLATE, BORDER, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 104, 120, 166, color=RED)

    _box_with_lines(d, 120, 140, 110, 52, "2. Whisper (STT)", [
        "Conversion forcee",
        "en texte brut seul",
        "Goulot d'information",
    ], colors.white, RED, RED, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 230, 246, 166, color=RED)

    _box_with_lines(d, 246, 140, 108, 52, "3. Perte Signaux", [
        "Accent, pauses, mots",
        "techniques mal transcrits",
        "Sans contexte visuel",
    ], colors.white, SLATE, BORDER, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 354, 370, 166, color=RED)

    _box_with_lines(d, 370, 140, 108, 52, "4. LLM Texte Seul", [
        "N'entend jamais l'audio",
        "Double latence STT+LLM",
        "2 modeles separes",
    ], colors.white, SLATE, BORDER, title_size=6.8, body_size=6.2)

    # Lane 2: Retained Gemma 4 E2B Native Audio Multimodal
    d.add(Rect(8, 10, 479, 110, rx=5, ry=5, fillColor=GREEN_BG, strokeColor=GREEN, strokeWidth=1.1))
    d.add(String(18, 105, "APPROCHE EDUCAST AI RETENUE : AUDIO-MULTIMODAL NATIF (GEMMA 4 E2B + CRITIC)", fontName=FONT_BOLD, fontSize=7.8, fillColor=GREEN))

    _box_with_lines(d, 16, 20, 92, 74, "1. Micro / Upload", [
        "MediaRecorder WebM",
        "+ jauge RMS live",
        "FFmpeg -> WAV",
        "16 kHz PCM16 Mono",
    ], colors.white, NAVY, NAVY_MID, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 108, 122, 57, color=GREEN)

    _box_with_lines(d, 122, 20, 128, 74, "2. Gemma 4 E2B (Ollama)", [
        "Encodeur USM Conformer",
        "305M (sans Whisper!)",
        "Lit directement la forme",
        "d'onde + /api/chat",
    ], TEAL_BG, TEAL_DARK, TEAL, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 250, 266, 57, color=GREEN)

    _box_with_lines(d, 266, 20, 105, 74, "3. RAG Hybride", [
        "Routage KG Stage 3",
        "+ Clusters Stage 2",
        "+ ChromaDB BGE-M3",
        "1 passe ou 2 passes",
    ], AMBER_BG, AMBER, AMBER, title_size=6.8, body_size=6.2)
    _draw_arrow_h(d, 371, 386, 57, color=GREEN)

    _box_with_lines(d, 386, 20, 92, 74, "4. Sortie Verifiee", [
        "Critic mDeBERTa-XNLI",
        "Citations Source Drawer",
        "Intent + Audio Replay",
        "Reponse TTS Tuteur",
    ], colors.white, GREEN, GREEN, title_size=6.8, body_size=6.2)

    return d


def draw_local_vs_api() -> Drawing:
    """Figure 3: Execution 100% Locale vs Connectivite Reseau & Budget VRAM/RAM (495 x 222 pt)."""
    d = Drawing(495, 222)
    d.add(Rect(0, 0, 495, 222, rx=6, ry=6, fillColor=BG_SOFT, strokeColor=BORDER, strokeWidth=0.7))

    # Left Block: 100% Local
    d.add(Rect(8, 10, 292, 202, rx=5, ry=5, fillColor=colors.white, strokeColor=TEAL, strokeWidth=1.1))
    d.add(Rect(8, 194, 292, 18, rx=4, ry=4, fillColor=TEAL_DARK, strokeColor=TEAL_DARK))
    d.add(String(16, 199.5, "100 % LOCAL HORS-LIGNE (ZERO CLE API REQUISE)", fontName=FONT_BOLD, fontSize=7.8, fillColor=colors.white))

    _box_with_lines(d, 16, 122, 276, 64, "Ollama CUDA Serveur Local (Port 11434 • F:\\Ollama\\models)", [
        "OLLAMA_MAX_LOADED_MODELS=1 (eviction automatique sur GTX 1650 Ti 4 Go)",
        "• qwen2.5:3b (1,9 Go)  : 100% GPU CUDA (~42-44 tok/s) — Stage 3 & Stage 4",
        "• qwen2.5vl:3b (3,2 Go): GPU/RAM (keep_alive=10s) — Stage 1 Images",
        "• gemma4:e2b (4,6 Go)  : Hybride 19/36 GPU+RAM (~34-52 tok/s) — Audio Natif",
    ], TEAL_BG, TEAL, TEAL, title_size=6.9, body_size=6.1)

    _box_with_lines(d, 16, 60, 276, 54, "Cache RAM CPU Persistant (HF_HUB_OFFLINE=1 • F:\\hf-cache)", [
        "• BAAI/bge-m3 : Vecteurs denses 1024d (CPU 6 threads, max_seq_length=384)",
        "• mDeBERTa-v3-base-mnli-xnli : Verification NLI (max_length=224, <=20 paires)",
        "Charges 1 seule fois en memoire via model_lifecycle.py",
    ], INDIGO_BG, INDIGO, INDIGO, title_size=6.9, body_size=6.1)

    _box_with_lines(d, 16, 18, 276, 35, "Modules CPU & Persistance Locale", [
        "PyMuPDF • python-pptx • python-docx • OpenCV • RapidOCR • FFmpeg • SQLite • ChromaDB",
    ], BG_CARD, SLATE, BORDER, title_size=6.9, body_size=6.0)

    # Right Block: Network & Extensibility
    d.add(Rect(310, 10, 177, 202, rx=5, ry=5, fillColor=colors.white, strokeColor=AMBER, strokeWidth=1.1))
    d.add(Rect(310, 194, 177, 18, rx=4, ry=4, fillColor=AMBER, strokeColor=AMBER))
    d.add(String(318, 199.5, "RESEAU & API CONFIGURABLES", fontName=FONT_BOLD, fontSize=7.8, fillColor=colors.white))

    _box_with_lines(d, 318, 114, 161, 72, "Edge-TTS (En ligne, SANS cle API)", [
        "• WebSocket neural Microsoft gratuit",
        "• Voix EN / FR / AR natives",
        "• 4 requetes paralleles max",
        "• Repli 3 niveaux + timeout 22s",
    ], AMBER_BG, AMBER, AMBER, title_size=6.8, body_size=6.1)

    _box_with_lines(d, 318, 18, 161, 88, "Passerelle Cloud Optionnelle (.env)", [
        "Client OpenAI-compatible unique :",
        "LLM_BASE_URL / VLM_BASE_URL /",
        "AUDIO_LLM_BASE_URL",
        "Permet bascule instantanee vers :",
        "NVIDIA NIM, OpenRouter, DashScope",
        "(Aucun changement de code Python)",
    ], BG_SOFT, NAVY, NAVY_MID, title_size=6.8, body_size=6.1)

    return d


# ---------------------------------------------------------------------------
# Construction du Contenu Complet (8 Chapitres)
# ---------------------------------------------------------------------------
def build_story() -> List:
    s: List = []

    # =======================================================================
    # PAGE DE COUVERTURE
    # =======================================================================
    s.append(Paragraph("RAPPORT TECHNIQUE COMPLET & DOSSIER DE SOUTENANCE", ST["cover_kicker"]))
    s.append(Paragraph("EduCast AI", ST["cover_title"]))
    s.append(Paragraph(esc(
        "Plateforme Agentique Multimodale pour la Transformation de Supports Pedagogiques "
        "Heterogenes en Podcasts Educatifs Multilingues Ancres, Verifies et Interactifs "
        "(Rendu 16-Bit Game Boy Advance & Questionnement Vocal Natif Sans Whisper)"
    ), ST["cover_subtitle"]))
    s.append(Spacer(1, 22 * mm))

    cover_summary = callout_box(
        "Synthese de Positionnement du Projet",
        [
            "<b>EduCast AI</b> transforme automatiquement des cours multimodaux (PDF mathematiques/scientifiques, slides PPTX, documents Word, notes libres, images/tableaux, fichiers audio et videos de cours) en dialogues pedagogiques bivoix (<b>Professeur</b> & <b>Etudiant Curieux</b>) en <b>Anglais, Francais et Arabe</b>.",
            "Contrairement aux generateurs monolithiques classiques (« prompt unique ») qui souffrent d'hallucinations et brisent la provenance, EduCast AI repose sur un <b>pipeline rigoureux en 6 etapes</b> separant clairement les <b>modeles fondation pre-entraines</b> et <b>trois modules algorithmiques R&D originaux</b> : (1) la Fusion Semantique Cross-Modale avec detection NLI de contradictions, (2) la Planification sur Graphe de Prerequis acyclique (DAG), et (3) l'Agent Critic Hybride (NLI + Dense + Symbolique) avec boucle d'auto-correction.",
            "L'application fonctionne <b>100 % localement sans cle API payante</b> sur materiel grand public (NVIDIA GTX 1650 Ti 4 Go VRAM / 12 Go RAM) grace a une orchestration memoire stricte sous <b>Ollama</b> (<code>qwen2.5:3b</code>, <code>qwen2.5vl:3b</code>, <code>gemma4:e2b</code> avec encodeur audio natif USM Conformer sans Whisper).",
        ],
        accent=TEAL,
        bg=TEAL_BG,
    )
    s.append(cover_summary)
    s.append(Spacer(1, 6))

    meta_tbl = make_table(
        ["Axe Technique", "Specification Exacte Verifiee dans le Codebase"],
        [
            ["Architecture Logicielle", "Backend FastAPI (Python 3.11) + Frontend React/TypeScript/Vite + Canvas HTML5 240x160 GBA"],
            ["Modeles IA Locaux (Ollama GPU)", "qwen2.5:3b (Redaction & KG) • qwen2.5vl:3b (Vision) • gemma4:e2b (Audio Natif USM Conformer)"],
            ["Modeles Semantiques CPU", "BAAI/bge-m3 (Embeddings multilingues 1024d) • MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (NLI)"],
            ["Audio & Perception (Sans Whisper)", "Gemma 4 E2B (USM Conformer 305M) • OpenCV Keyframes • RapidOCR • PyMuPDF/PPTX/DOCX • Diarisation"],
            ["Synthese Vocale & Lip-Sync", "Edge-TTS neural (EN/FR/AR, 4x parallele, sans cle API) + Web Audio API AnalyserNode RMS 12 FPS"],
            ["Stockage & Indexation", "SQLite WAL (data/educast.db) + ChromaDB Vectoriel + Artefacts statiques (/media/audio, /artifacts)"],
            ["Environnement Materiel Cible", "HP Pavilion Gaming • Ryzen 5 4600H • 11,4 Go RAM usable • GTX 1650 Ti 4 Go VRAM • Disque F:\\"],
            ["Tests Automatises", "Suite Pytest : 8/8 tests passes (Perception audio reelle, Voice RAG E2E, Stages 1-5, Smoke API)"],
        ],
        col_widths=[145, 354],
    )
    s.append(meta_tbl)
    s.append(Spacer(1, 10))

    s.append(Paragraph(
        "<font color='#64748B'><i>Racine du code source : C:\\Users\\user\\.gemini\\antigravity\\scratch\\educast-ai  •  Date du rapport : Novembre 2026</i></font>",
        ST["caption"],
    ))

    s.append(NextPageTemplate("BodyTemplate"))
    s.append(PageBreak())

    # =======================================================================
    # CHAPITRE 1 : SYNTHESE EXECUTIVE & PROBLEMATIQUE
    # =======================================================================
    s.extend(chapter_heading("1", "Synthese Executive, Problematique & Objectifs", Paragraph("1.1 Constat Initial et Limites de l'Etat de l'Art", ST["h2"])))
    s.append(Paragraph(
        "Les etudiants et enseignants disposent aujourd'hui de supports de cours eclates sur de multiples formats : "
        "polycopies PDF charges de formules LaTeX, diaporamas PowerPoint synthetiques, enregistrements video ou vocaux de cours magistraux, "
        "photos de tableaux blancs et notes manuscrites ou numeriques. Les solutions commerciales actuelles (type <i>NotebookLM</i> ou generateurs "
        "« PDF-to-Audio » classiques) presentent quatre faiblesses majeures dans un contexte academique exigeant :",
        ST["body"],
    ))
    s.append(bullet("<b>Absence de veritable fusion cross-modale</b> : la plupart des outils se contentent de concatener du texte extrait ou d'ignorer l'alignement temporel/structurel entre ce qu'un enseignant dit a l'oral et la diapositive projetee au meme instant."))
    s.append(bullet("<b>Risque d'hallucination non controle</b> : en generation libre par un LLM, des formules sont alterees, des exemples inventes et des affirmations ne sont reliees a aucune page ni diapositive source verifiable."))
    s.append(bullet("<b>Rupture de l'ordre pedagogique</b> : un podcast genere directement depuis un ensemble de fichiers disparates saute souvent d'un concept avance a une notion introductive sans respecter les prerequis logiques."))
    s.append(bullet("<b>Dependance au Cloud et cascades STT (Whisper)</b> : les assistants vocaux classiques convertissent d'abord la voix en texte via Whisper avant de solliciter un LLM textuel, ce qui detruit la multimodalite acoustique native et impose souvent des API payantes."))

    s.append(Paragraph("1.2 Les Quatre Piliers d'EduCast AI", ST["h2"]))
    s.append(make_table(
        ["Pilier", "Approche Classique (Limites)", "Solution EduCast AI (Verifiee dans le Code)"],
        [
            ["1. Multimodalite authentique", "Texte seul ou STT Whisper cascade", "7 extracteurs specialises (PDF, PPTX, DOCX, TXT, Image VLM+OCR, Video double piste, Audio natif Gemma 4 E2B Conformer sans Whisper)."],
            ["2. R&D Algorithmique explicite", "Boite noire LLM unique", "Fusion semantique + NLI + PageRank (Stage 2), DAG topologique NetworkX (Stage 3), Critic multi-signal NLI/Dense/Symbolique (Stage 4)."],
            ["3. Tracabilite & Souverainete", "Aucune citation ; cle Cloud requise", "Pointeurs immuables (page, slide, timestamp, bbox) + Source Drawer interactif ; execution 100 % locale via Ollama CUDA sans cle payante."],
            ["4. Pedagogie & Interaction", "Lecteur MP3 passif", "Scene RPG 16-bit Game Boy Advance 240x160 (lip-sync RMS temps reel) + Ask the Podcast (Texte & Voix Native) avec reponse parlee."],
        ],
        col_widths=[105, 130, 264],
    ))

    # =======================================================================
    # CHAPITRE 2 : ARCHITECTURE GENERALE & FONCTIONNEMENT
    # =======================================================================
    s.extend(chapter_heading("2", "Architecture Generale & Fonctionnement de Bout en Bout", Paragraph("2.1 Vue d'Ensemble du Pipeline en 6 Etapes", ST["h2"])))
    s.append(Paragraph(
        "Le pipeline est orchestre de maniere asynchrone par <code>run_full_pipeline()</code> dans "
        "<code>backend/app/pipeline/orchestrator.py</code>, avec diffusion continue de l'avancement en <b>Server-Sent Events (SSE)</b> "
        "vers le composant frontend <code>PipelineTracker.tsx</code>. Chaque source deposee est d'abord convertie en "
        "<code>ExtractedUnit</code> immutables portant un <code>ProvenancePointer</code> complet, puis fusionnee, ordonnee, redigee, "
        "verifiee, vocalisee et compilee dans un <code>EpisodeManifest</code>.",
        ST["body"],
    ))
    s.append(KeepTogether([
        draw_global_architecture(),
        Paragraph("<b>Figure 1 :</b> Architecture complete du pipeline agentique multimodal en 6 etapes et du module interactif Ask the Podcast.", ST["caption"]),
    ]))

    s.append(Paragraph("2.2 Detail Operationnel Etape par Etape", ST["h2"]))
    s.append(make_table(
        ["Etape", "Entrees", "Traitements Executes", "Sorties & Optimisations"],
        [
            ["Stage 1\nPerception", "Fichiers heterogenes uploades",
             "• PDF : PyMuPDF avec normalisation accents combinants NFD->NFC & correction espacement LaTeX.\n"
             "• PPTX / DOCX / TXT : extraction slides/notes/paragraphes avec titres hierarchiques.\n"
             "• Images : RapidOCR (bounding boxes) + Qwen2.5-VL 3B (formules LaTeX & schema).\n"
             "• Audio / Video : FFmpeg 16 kHz mono -> segmentation pauses (<= 28 s) -> Gemma 4 E2B Conformer + diarisation acoustique KMeans ; keyframes OpenCV HSV.",
             "Liste d'ExtractedUnit + ProvenancePointer + cache SQLite (extracted_units)."],
            ["Stage 2\nFusion (R&D)", "Unites Stage 1 multi-sources",
             "Calcul embeddings BGE-M3 -> alignement audio/visuel hybride -> clustering agglomeratif pondere par richesse -> extraction phrases complementaires -> detection contradictions mDeBERTa-XNLI -> PageRank + importance.",
             "FusedKnowledgeCluster + FusionMetrics + indexation ChromaDB (avec cache SQLite si sources inchangees)."],
            ["Stage 3\nKnowledge DAG", "Clusters classes + titres cours",
             "Filtrage en-tetes/bibliographies + echantillonnage uniforme sur tout le document -> extraction Qwen 2.5 3B (ou repli deterministe par section) -> graphe oriente prerequis -> cassage cycles NetworkX -> tri topologique.",
             "Graphe EducationalKnowledge\nGraph acyclique sauvegarde dans knowledge_graphs."],
            ["Stage 4\nAgents & Critic", "Knowledge Graph + Clusters + Config",
             "• Planner : decoupage 2-5 chapitres calibres a 145 mots/min.\n"
             "• Writer : boucle continuation multi-tours avec prefixe KV statique & verrouillage strict EN/FR/AR.\n"
             "• Critic : 1 appel batch BGE-M3 + max 20 paires mDeBERTa-XNLI + verif symbolique + <= 2 reecritures.",
             "Dialogue VerifiedDialogueTurn avec score G(t), regens, emotes et citations."],
            ["Stage 5\nSynthese TTS", "Tours dialogues verifies",
             "Nettoyage balises LaTeX/SSML (_clean_for_speech), prosodie emotionnelle, 4 appels asynchrones paralleles Edge-TTS (timeout 22 s, 3 niveaux de repli), mesure duree MP3 reelle via Mutagen.",
             "Fichiers MP3 (/media/audio/{ep_id}/) + durees exactes."],
            ["Stage 6\nSync & Player", "Tours + Audio URL + Metriques",
             "Assemblage chronologique (pause inter-tours 0,35 s), calcul precision tracabilite, taux de violation DAG, taux d'affirmations non supportees, sauvegarde manifeste SQLite.",
             "EpisodeManifest JSON pilotant le Canvas GBA 240x160 et l'Evaluation."],
        ],
        col_widths=[60, 74, 243, 122],
    ))

    s.append(Spacer(1, 5))
    s.append(Paragraph("2.3 Fonctionnement de « Ask the Podcast » (Texte + Voix Native Sans Whisper)", ST["h2"]))
    s.append(Paragraph(
        "L'assistant <b>Ask the Podcast</b> (<code>AskPodcastSidebar.tsx</code> + <code>backend/app/rag/ask_podcast.py</code>) permet a "
        "l'etudiant de mettre le podcast en pause a tout moment et de poser une question par <b>ecrit</b> ou par <b>voix</b>. Pour respecter "
        "strictement la multimodalite native sans conversion STT intermediaire par Whisper, les requetes vocales suivent une architecture "
        "directement basee sur la forme d'onde dans l'encodeur <b>USM Conformer</b> de <b>Gemma 4 E2B</b> :",
        ST["body"],
    ))
    s.append(KeepTogether([
        draw_voice_vs_whisper(),
        Paragraph("<b>Figure 2 :</b> Comparaison entre la cascade Whisper rejetee (perte de multimodalite) et l'architecture Audio-Multimodale Native retenue.", ST["caption"]),
    ]))
    s.append(bullet("<b>Capture & Normalisation Audio</b> : Le navigateur enregistre le micro via l'API Web <code>MediaRecorder</code> avec jauge de niveau RMS temps reel (Web Audio <code>AnalyserNode</code>, limite 45 s) ou accepte l'import d'un fichier audio (<code>.wav</code>, <code>.mp3</code>, <code>.webm</code>, <code>.m4a</code>, <code>.ogg</code>, <= 25 Mo). Le backend normalise en WAV 16 kHz mono PCM16 via FFmpeg (<= 60 s)."))
    s.append(bullet("<b>Chemin Rapide 1-Passe (petits cours <= 8 clusters et <= 6000 caracteres)</b> : Les octets WAV bruts + les sources numerotees [Source 1..N] + le contexte du tour actif en pause sont envoyes en un seul appel <code>chat_audio_json</code> a <code>gemma4:e2b</code>."))
    s.append(bullet("<b>Chemin Scalable 2-Passes (grands cours, ex. PDF 24-43 unites)</b> : (1) <i>Routage d'intention acoustique</i> : l'audio brut + le catalogue compact des concepts du graphe Stage 3 sont transmis a Gemma 4 E2B pour obtenir les <code>matched_concept_ids</code> et une requete semantique ciblee ; (2) <i>Recuperation hybride</i> : combinaison ChromaDB (<code>BAAI/bge-m3</code>) + clusters lies aux concepts KG ; (3) <i>Generation ancree</i> : la forme d'onde WAV originale + les 6 meilleurs extraits documentaires sont re-injectes ensemble dans Gemma 4 E2B pour produire la reponse dans la langue demandee (EN/FR/AR)."))
    s.append(bullet("<b>Verification & Reponse Parlee</b> : La reponse generee est verifiee par le meme Critic Stage 4 (<code>score_turn_groundedness</code>) et peut etre lue a haute voix via <code>Edge-TTS</code> (<code>answer_audio_url</code>) avec lecture de la question enregistree et affichage des citations cliquables vers le Source Drawer."))

    s.append(Paragraph("2.4 Moteur Graphique 16-Bit GBA (240x160) & Lip-Sync Web Audio", ST["h2"]))
    s.append(Paragraph(
        "Le lecteur ne repose pas sur une video pre-calculee lourde mais sur un moteur deterministe a <b>12 FPS</b> en resolution native "
        "<b>Game Boy Advance 240x160</b> (<code>GbaStageCanvas.tsx</code>) mis a l'echelle par multiples entiers stricts (2x = 480x320, 3x = 720x480) "
        "avec <code>imageSmoothingEnabled = false</code> et une palette strictement conforme aux 15 bits RGB555 du materiel GBA "
        "(<code>palette.ts</code>). Le flux audio HTML5 est branche dans <code>audioEngine.ts</code> sur un <code>AnalyserNode</code> Web Audio "
        "calculant l'amplitude <b>RMS temps reel</b> pour animer la bouche des sprites sur 3 etats (bouche fermee, mi-ouverte, grande ouverte), "
        "synchronise avec les clignements d'yeux, bulles d'emotions (<code>!</code>, <code>?</code>, <code>bulb</code>, <code>note</code>), "
        "effets sonores 8-bit duckes automatiquement et machine a ecrire multilingue (support RTL arabe inclus).",
        ST["body"],
    ))

    # =======================================================================
    # CHAPITRE 3 : CONTRIBUTIONS R&D ORIGINALES & FORMULES MATHEMATIQUES
    # =======================================================================
    chap3_intro = Paragraph(
        "Une exigence centrale d'evaluation academique consiste a distinguer les composants pre-entraines (fournis par la litterature/open-source) "
        "des <b>algorithmes originaux developpes specifiquement dans le projet</b>. Le code isole ces contributions dans les Stages 2, 3 et 4.",
        ST["body"],
    )
    s.extend(chapter_heading("3", "Contributions R&D Originales & Formules Exactes", chap3_intro))

    s.append(Paragraph("3.1 Stage 2 : Noyaux d'Alignement, Richesse, Contradictions & PageRank", ST["h2"]))

    s.append(formula_card(
        "1. Affinite d'Alignement Cross-Modal (stage2_fusion/aligner.py)",
        "A_ij = alpha * max(0, cos(e_i, e_j)) + beta * K_prox(i, j) + gamma * L_ij   (seuil >= 0.58)",
        "Avec <b>alpha = 0.60</b> (similarite cosinus BGE-M3), <b>beta = 0.25</b> (noyau gaussien de proximite : sigma_t = 25.0 s intra-video ou sigma_s = 0.15 sur position normalisee inter-sources), et <b>gamma = 0.15</b> (indice de Jaccard lexical sur termes techniques >= 3 car. et commandes LaTeX). Relie chaque segment oral a la diapositive/keyframe la plus pertinente.",
    ))

    s.append(formula_card(
        "2. Score de Richesse Informationnelle & Synthese Non-Redondante (stage2_fusion/deduplicator.py)",
        "R(u_i) = 0.40 * min_norm(log(1 + tokens)/6) + 0.25 * I_formula + 0.20 * I_visual + 0.15 * LexDensity",
        "Les unites sont regroupees par <b>Clustering Agglomeratif (Average Linkage)</b> sur distance cosinus <code>d_ij = 1 - sim(e_i, e_j)</code> avec seuil de distance <code>1 - 0.84 = 0.16</code>. L'unite canonique maximise R(u_i) ; les autres unites du cluster n'ajoutent au maximum que 4 phrases nouvelles dont la similarite maximale avec le texte canonique est inferieure a <b>0.78</b> (<code>FUSION_NOVEL_THRESHOLD</code>), tout en conservant 100 % des <code>ProvenancePointer</code>.",
    ))

    s.append(formula_card(
        "3. Detection Bidirectionnelle de Contradictions (stage2_fusion/contradiction.py)",
        "Flag si (source_a != source_b) et (0.62 <= cos(e_a, e_b) <= 0.96) et max(P_con(a->b), P_con(b->a)) >= 0.70",
        "Filtre jusqu'a 40 paires inter-sources proches semantiquement puis execute <code>mDeBERTa-v3-base-mnli-xnli</code> dans les deux sens (max_length=224). Permet au dialogue pedagogique de signaler explicitement les divergences entre polycopie et notes.",
    ))

    s.append(formula_card(
        "4. Score d'Importance Pedagogique & Centralite PageRank (stage2_fusion/importance.py)",
        "I(C_k) = 0.40 * PR(C_k) + 0.35 * M(C_k) + 0.25 * E(C_k)",
        "Ou <code>PR(C_k)</code> est le PageRank pondere normalise sur le graphe des clusters (aretes si cos > 0.55), <code>M(C_k)</code> le ratio de repetition cross-modale (modalites presentes / modalites totales du cours), et <code>E(C_k)</code> l'emphase pedagogique (titre niveau 1-2 : +0.35, formule : +0.35, mots-cles EN/FR/AR tels que theoreme, important, definition : +0.30).",
    ))

    s.append(Paragraph("3.2 Stage 3 & Stage 4 : Graphe de Prerequis DAG & Critic Multi-Signal", ST["h2"]))

    s.append(formula_card(
        "5. Construction Deterministe du DAG Pedagogique (stage3_knowledge/graph_builder.py)",
        "Selection top-18 clusters (substantiels + stride uniforme) -> Graphe NetworkX -> Cassage cycles + Tri Topologique",
        "Pour eviter l'amnésie des petits LLM 3B sur de gros PDF, Stage 3 filtre en-tetes/URLs bibliographiques, echantillonne uniformement tout le document, et garantit un repli deterministe sur les sections si le JSON du LLM est tronque. Tout cycle dans le graphe oriente des prerequis est brise deterministement (suppression de l'arete de plus faible poids) avant le tri topologique trie par niveau de difficulte croissant.",
    ))

    s.append(formula_card(
        "6. Garde-Fou Hallucination Critic Hybride (stage4_agents/critic.py)",
        "g(c_r) = 0.55 * S_NLI(c_r) + 0.25 * S_sem(c_r) + 0.20 * S_sym(c_r)    |    G(t) = 0.60 * mean(g) + 0.40 * min(g)",
        "Chaque tour est decoupe en affirmations atomiques declenchees (hors phatiques/questions courtes). <code>S_NLI</code> provient de mDeBERTa-XNLI (penalise les contradictions reelles lorsque entailment < 0.12), <code>S_sem</code> de BGE-M3, et <code>S_sym</code> verifie deterministement la presence exacte des nombres, pourcentages et symboles LaTeX dans la source. Les tours sous le seuil <b>0.75</b> (ou avec une contradiction >= 0.50) declenchent jusqu'a <b>2 reecritures ciblees</b> (optimisees par l'affirmation la plus risquee par tour et plafonnees a 20 paires NLI/episode pour tourner en ~25 s sur CPU).",
    ))

    # =======================================================================
    # CHAPITRE 4 : CHOIX DES MODELES, JUSTIFICATIONS & "WHY NOT OTHER?"
    # =======================================================================
    s.extend(chapter_heading("4", "Choix des Modeles, Combinaisons & « Why Not Other ? »", Paragraph("4.1 Pourquoi Plusieurs Modeles Specialises Plutot qu'un Monolithe Unique ?", ST["h2"])))
    s.append(Paragraph(
        "C'est l'une des questions les plus frequentes devant un jury : <i>« Pourquoi combiner Qwen 2.5, Qwen2.5-VL, Gemma 4 E2B, "
        "BGE-M3 et mDeBERTa au lieu d'utiliser un seul gros modele Omni comme GPT-4o ou Gemini ? »</i> La reponse repose sur quatre "
        "raisons techniques et scientifiques mesurables :",
        ST["body"],
    ))
    s.append(bullet("<b>Contrainte materielle locale (4 Go VRAM)</b> : Un modele Omni universel de qualite equivalente (> 14B-70B) est impossible a charger sur une GTX 1650 Ti 4 Go VRAM. En scindant par tache (<code>qwen2.5:3b</code> 1,9 Go a 100 % sur GPU pour le texte, <code>gemma4:e2b</code> a la demande pour l'audio, encodeurs leger sur CPU), on garde une grande vitesse d'execution localement."))
    s.append(bullet("<b>Separation de la generation et de la verification (Anti-biais)</b> : Evaluer le texte genere par Qwen avec Qwen lui-meme (« LLM-as-a-Judge ») cree un biais circulaire. Utiliser <code>mDeBERTa-XNLI</code> (architecture discriminative encodeur croise NLI) + <code>BGE-M3</code> + verification symbolique donne un garde-fou objectif, deterministe et reproductible."))
    s.append(bullet("<b>Efficacite vectorielle & cout zero</b> : Indexer un cours et calculer une matrice de similarite de 50x50 unites prend < 1 seconde avec BGE-M3 en local, contre des centaines d'appels LLM lents et couteux."))
    s.append(bullet("<b>Absence totale de Whisper (Multimodalite reelle)</b> : Remplacer Whisper par <code>gemma4:e2b</code> garantit que la voix et l'audio de cours entrent directement comme modalite acoustique continue dans le modele de langage."))

    s.append(Paragraph("4.2 Tableau Recapitulatif des Modeles Retenus", ST["h2"]))
    s.append(make_table(
        ["Role dans EduCast AI", "Modele Retenu", "Taille / Empreinte", "Execution", "Justification Principale"],
        [
            ["Perception Audio Native & Voice RAG", "Gemma 4 E2B (Ollama)", "4,6 Go (2,3B actifs, USM Conformer 305M)", "Hybride GPU (19/36 couches) + RAM", "Encodeur audio natif sans Whisper ; repond en 1,6-10 s a chaud a 34-52 tok/s."],
            ["Planification, Dialogue & RAG Texte", "Qwen 2.5 3B Instruct", "1,9 Go (Q4_K_M)", "100 % GPU CUDA GTX 1650 Ti", "Excellent suivi JSON, multilingue EN/FR/AR robuste, tres rapide (~42-44 tok/s)."],
            ["Comprehension Diagrammes / Slides", "Qwen2.5-VL 3B + RapidOCR", "3,2 Go + ~15 Mo ONNX", "GPU sequentiel (keep_alive=10s) + CPU", "OCR exact des bounding boxes + interpretation LaTeX/graphiques par VLM."],
            ["Embeddings Semantiques", "BAAI/bge-m3", "~2,2 Go RAM (1024 dim)", "CPU 6 threads (cache RAM persistant)", "Reference open-source multilingue (> 100 langues dont EN/FR/AR)."],
            ["Verification NLI & Contradictions", "mDeBERTa-v3-base-\nmnli-xnli", "~1,1 Go RAM (DeBERTa-v3)", "CPU 6 threads (cache RAM persistant)", "Classifieur NLI 3 classes (Entailment / Neutral / Contradiction) multilingue leger."],
            ["Synthese Vocale Dual-Host", "Edge-TTS Neural", "Client leger sans GPU", "WebSocket gratuit sans cle", "Voix neuronales expressives EN/FR/AR + controle prosodie SSML."],
        ],
        col_widths=[90, 96, 84, 96, 133],
    ))

    s.append(Paragraph("4.3 Analyse Comparative : « Why This Model & Why Not Other ? »", ST["h2"]))
    s.append(make_table(
        ["Composant", "Choix Retenu", "Alternatives Ecartees", "Pourquoi les alternatives n'ont pas ete retenues"],
        [
            ["Audio Natif (RAG & Stage 1)", "Gemma 4 E2B (USM Conformer)",
             "• faster-whisper / Whisper\n• Gemma 3n E2B (7,3 Go)\n• Qwen2.5-Omni-3B / Phi-4-MM",
             "• Whisper : STT pur -> detruit la multimodalite (interdit par contrainte projet).\n"
             "• Gemma 3n E2B : 7,3 Go dans Ollama (trop lourd pour 11,4 Go RAM + 4 Go VRAM).\n"
             "• Qwen2.5-Omni / Phi-4-MM : absents du registre Ollama 0.40 ou OOM en FP16 PyTorch."],
            ["LLM Dialogue & Graphe KG", "Qwen 2.5 3B",
             "• Gemma 4 E2B partout\n• Llama 3.2 3B\n• Mistral 7B / Qwen 7B\n• GPT-4o / Claude",
             "• Gemma 4 E2B fait 4,6 Go (deborde sur CPU en 19/36 couches, 2x plus lourd que Qwen 2.5 3B qui tient 100 % en VRAM pour generer un episode entier).\n"
             "• Llama 3.2 3B : moins bon en arabe et JSON structure ; 7B : deborde 4 Go VRAM.\n"
             "• Cloud : viole l'objectif zero cle API."],
            ["Perception Visuelle", "RapidOCR + Qwen2.5-VL 3B",
             "• Tesseract seul\n• VLM seul sans OCR\n• LLaVA 1.5 7B",
             "• Tesseract seul : echoue sur les schemas, courbes et relations visuelles.\n"
             "• VLM seul : peut halluciner du texte fin et ne donne pas de bounding boxes exactes.\n"
             "• LLaVA 7B : trop lent/lourd sur 4 Go VRAM et plus faible en texte/formules que Qwen2.5-VL."],
            ["Embeddings", "BAAI/bge-m3",
             "• OpenAI text-embedding-3\n• all-MiniLM-L6-v2\n• multilingual-e5-small",
             "• OpenAI : dependance reseau + cout par token.\n"
             "• MiniLM : anglais uniquement (echec en francais/arabe).\n"
             "• e5-small : plus leger mais moindre discrimination fine sur formulations mathematiques."],
            ["Critic & NLI", "mDeBERTa-v3-\nmnli-xnli",
             "• LLM-as-a-Judge (Qwen)\n• Similarite cosinus seule",
             "• LLM-as-a-Judge : lent, stochastique, biais de complaisance avec ses propres generations.\n"
             "• Cosinus seul : incapable de distinguer une contradiction logique (« n'utilise pas » vs « utilise »)."],
            ["Synthese TTS", "Edge-TTS",
             "• Coqui XTTS-v2 local\n• Bark\n• ElevenLabs / OpenAI TTS",
             "• XTTS-v2 : ~2-3 Go VRAM supplementaires (entrerait en conflit CUDA avec Ollama) et generation lente.\n"
             "• Bark : tres lent sur CPU et instable en arabe/francais long.\n"
             "• ElevenLabs : payant avec quota strict et cle API obligatoire."],
            ["Base & Stockage", "SQLite + ChromaDB + NetworkX",
             "• PostgreSQL + pgvector\n• Neo4j\n• Pinecone / Weaviate",
             "Architecture zero-administration : un seul fichier SQLite WAL + ChromaDB persistant + graphe DAG en memoire NetworkX sans service Docker externe a configurer le jour de la demo."],
        ],
        col_widths=[64, 86, 108, 241],
    ))

    # =======================================================================
    # CHAPITRE 5 : AVEC API VS SANS API (100 % LOCAL) & GESTION MATERIELLE
    # =======================================================================
    chap5_intro = Paragraph(
        "Pour repondre sans ambiguite a la question <i>« Qu'est-ce qui necessite internet ou une API dans votre application ? »</i>, "
        "la Figure 3 et le tableau ci-dessous separent exactement l'execution locale souveraine des passerelles reseau.",
        ST["body"],
    )
    s.extend(chapter_heading("5", "Avec API vs Sans API (100 % Local) & Contraintes Materielles", chap5_intro))
    s.append(KeepTogether([
        draw_local_vs_api(),
        Paragraph("<b>Figure 3 :</b> Repartition exacte entre composants 100 % locaux hors-ligne et services reseau / passerelles configurables.", ST["caption"]),
    ]))

    s.append(Paragraph("5.1 Classification Precise des Composants (Local vs Reseau vs Cloud)", ST["h2"]))
    s.append(make_table(
        ["Categorie", "Composants Concernes", "Cle API ?", "Internet requis ?", "Comportement & Fichiers"],
        [
            ["1. Local 100 % Hors-Ligne",
             "Qwen 2.5 3B, Qwen2.5-VL 3B, Gemma 4 E2B (Ollama CUDA), BGE-M3, mDeBERTa-XNLI (HF_HUB_OFFLINE=1), RapidOCR, PyMuPDF, OpenCV, FFmpeg, NetworkX, SQLite, ChromaDB, Canvas GBA & Web Audio",
             "NON", "NON",
             "Modele Ollama stocke sur F:\\Ollama\\models ; caches HF sur F:\\hf-cache. Aucune donnee de cours ne quitte la machine."],
            ["2. Service Reseau Gratuit Sans Cle",
             "Edge-TTS (Stage 5 Synthese Vocale + Reponse vocale Tuteur dans Ask the Podcast)",
             "NON", "OUI",
             "Utilise le service WebSocket neural gratuit de Microsoft Edge (voix EN/FR/AR). Ne requiert aucune carte ni cle secrete."],
            ["3. API Cloud Optionnelle (Configurable)",
             "Passerelle LLM / VLM / Audio-LLM via .env (NVIDIA NIM, OpenRouter, DashScope, OpenAI)",
             "OUI (si activee)", "OUI (si activee)",
             "Dans backend/app/services/llm_client.py, changer LLM_BASE_URL et LLM_API_KEY dans .env bascule vers un LLM Cloud plus puissant (ex. 7B/72B) sans modifier une ligne de code Python."],
        ],
        col_widths=[84, 168, 52, 54, 141],
    ))

    s.append(Paragraph("5.2 Inventaire Complet des Endpoints API FastAPI Internes", ST["h2"]))
    s.append(make_table(
        ["Methode & Route", "Module Python", "Role Exact"],
        [
            ["GET /api/health", "app/main.py", "Retourne etat serveur, GPU/CPU, modeles LLM/VLM/Audio-LLM, BGE-M3, NLI et provider TTS."],
            ["POST /api/courses & GET/DELETE", "app/api/courses.py", "Cree, liste, inspecte ou supprime un cours dans SQLite."],
            ["POST /api/courses/{id}/upload & /notes", "app/api/courses.py", "Upload multipart (PDF/PPTX/DOCX/Images/Audio/Video) ou notes brutes + extraction Stage 1 immediate."],
            ["GET /api/courses/sources/{id}/pdf-page & /text-preview", "app/api/courses.py", "Rend la page PDF exacte en PNG (150 DPI via PyMuPDF) ou extrait les unites pour le Source Drawer."],
            ["POST /api/courses/{id}/generate", "app/api/generation.py", "Lance run_full_pipeline en tache de fond et retourne un job_id."],
            ["GET /api/jobs/{id}/stream & /history", "app/api/generation.py", "Diffuse la progression temps reel Stages 1->6 via SSE (EventSourceResponse)."],
            ["GET /api/episodes, /voices, /fusion, /knowledge-graph", "app/api/generation.py", "Catalogue voix EN/FR/AR, liste/detail des EpisodeManifest, clusters Stage 2 et graphe DAG Stage 3."],
            ["POST /api/rag/ask", "app/rag/ask_podcast.py", "Ask the Podcast texte : ChromaDB + KG Stage 3 + Qwen 2.5 3B + Critic Stage 4."],
            ["POST /api/rag/ask-voice", "app/api/rag.py + ask_podcast.py", "Ask the Podcast vocal natif : Audio brut -> FFmpeg WAV -> Gemma 4 E2B USM Conformer -> RAG + Critic + MP3 Tuteur."],
            ["GET /api/evaluation/dashboard & POST /ablations/run", "app/api/evaluation.py", "Agregation metriques globales et execution des 3 etudes d'ablation (Fusion, Critic, DAG)."],
        ],
        col_widths=[160, 108, 231],
        mono_cols=[0, 1],
    ))

    s.append(KeepTogether([
        Paragraph("5.3 Ingenierie Materielle sur PC Portable (4 Go VRAM / 12 Go RAM)", ST["h2"]),
        callout_box(
            "Optimisations Memoire & Disque Implementees pour GTX 1650 Ti (4 Go VRAM)",
            [
                "<b>1. Stockage deporte sur F:\\</b> : Le disque systeme C:\\ ne disposant que de ~2,5-3 Go libres, Ollama (<code>OLLAMA_MODELS=F:\\Ollama\\models</code>) et HuggingFace (<code>F:\\hf-cache</code>) ont ete deplaces vers F:\\ (~228 Go libres).",
                "<b>2. Gestion sequentielle stricte sous Ollama</b> : <code>OLLAMA_MAX_LOADED_MODELS=1</code> et <code>OLLAMA_NUM_PARALLEL=1</code> empechent toute collision VRAM entre <code>qwen2.5:3b</code> (1,9 Go), <code>qwen2.5vl:3b</code> (3,2 Go) et <code>gemma4:e2b</code> (4,6 Go). <code>qwen2.5vl</code> utilise un <code>keep_alive='10s'</code> pour liberer la VRAM immediatement apres l'etape vision.",
                "<b>3. Persistance RAM CPU & Optimisation Stage 4</b> : Au lieu de recharger BGE-M3 et mDeBERTa depuis le disque a chaque tour (ce qui prenait ~15-24 min), <code>model_lifecycle.py</code> conserve les deux modeles chauds en RAM avec <code>HF_HUB_OFFLINE=1</code>, 6 threads CPU et troncature calibree (<code>max_seq_length=384</code> / <code>max_length=224</code>), reduisant le Critic a ~25 s.",
                "<b>4. Impact du disque dur mecanique (HDD)</b> : Lorsque <code>qwen2.5:3b</code> est prechauffe au demarrage et que l'utilisateur lance une premiere question vocale <code>gemma4:e2b</code>, Ollama doit decharger Qwen et lire 4,6 Go depuis F:\\ (~257 s a >420 s selon charge disque/RAM) ; une fois chaud, l'inference audio ne prend ensuite que <b>1,24 s a 9,91 s</b>.",
            ],
            accent=NAVY,
            bg=BG_CARD,
        ),
    ]))

    # =======================================================================
    # CHAPITRE 6 : ARCHITECTURE COMPLETE DES FICHIERS
    # =======================================================================
    s.extend(chapter_heading("6", "Architecture Complete des Fichiers du Projet", Paragraph("6.1 Arborescence Verifiee du Depot", ST["h2"])))
    tree_text = (
        "educast-ai/<br/>"
        "|-- .env / .env.example                 # Configuration LLM, VLM, Audio-LLM (Gemma 4 E2B), fusion, critic, TTS<br/>"
        "|-- README.md / start_educast.ps1       # Documentation + Script PowerShell lancement 3 services (Ollama/API/Vite)<br/>"
        "|-- educast_architecture_explained.png  # Schema visuel synthetique d'architecture<br/>"
        "|-- EduCast_AI_Rapport_Technique_Complet.pdf  # Present rapport technique complet<br/>"
        "|-- docs/generate_technical_report.py   # Generateur Python reproductible du rapport PDF<br/>"
        "|-- evaluation/run_ablations.py         # Harnais CLI d'etudes d'ablation (Fusion vs Naif, Critic, DAG)<br/>"
        "|-- backend/<br/>"
        "|   |-- requirements.txt                # Dependances backend Python 3.11 (sans faster-whisper)<br/>"
        "|   |-- app/<br/>"
        "|   |   |-- main.py / config.py         # Application FastAPI, lifespan warmup Ollama, /api/health, Settings Pydantic<br/>"
        "|   |   |-- models/schemas.py           # Contrats Pydantic (Provenance, Clusters, DAG, Manifeste, AskPodcast)<br/>"
        "|   |   |-- api/                        # Routes REST/SSE (courses.py, generation.py, rag.py, evaluation.py)<br/>"
        "|   |   |-- pipeline/<br/>"
        "|   |   |   |-- orchestrator.py         # Chef d'orchestre asynchrone Stages 1->6 + cache SQLite S2/S3<br/>"
        "|   |   |   |-- stage1_perception/      # dispatcher.py, documents.py, visual_ocr.py, audio_video.py, common.py<br/>"
        "|   |   |   |-- stage2_fusion/          # embeddings.py, aligner.py, deduplicator.py, contradiction.py, importance.py, engine.py<br/>"
        "|   |   |   |-- stage3_knowledge/       # graph_builder.py (extraction concepts, cassage cycles, tri DAG)<br/>"
        "|   |   |   |-- stage4_agents/          # planner.py, writer.py, critic.py<br/>"
        "|   |   |   |-- stage5_tts/             # synthesizer.py (Edge-TTS multilingue + TTS reponse RAG)<br/>"
        "|   |   |   `-- stage6_sync/            # manifest.py (compilation manifeste & metriques episode)<br/>"
        "|   |   |-- rag/ask_podcast.py          # RAG Multimodal Texte (Qwen) & Voix Native (Gemma 4 E2B Conformer)<br/>"
        "|   |   |-- services/                   # llm_client.py, model_lifecycle.py, job_manager.py (SSE)<br/>"
        "|   |   `-- storage/                    # db.py (SQLite WAL), vector_store.py (ChromaDB)<br/>"
        "|   `-- tests/                          # test_api_smoke.py, test_pipeline_stages.py, test_voice_multimodal.py<br/>"
        "`-- frontend/src/<br/>"
        "    |-- App.tsx / types/educast.ts / api/client.ts   # Navigation 4 onglets, types TS, client HTTP/FormData<br/>"
        "    |-- pages/                          # LandingPage.tsx, WorkspacePage.tsx, PlayerPage.tsx, DashboardPage.tsx<br/>"
        "    |-- components/                     # PipelineTracker.tsx, SourceDrawer.tsx, AskPodcastSidebar.tsx<br/>"
        "    `-- gba/                            # palette.ts, tilemap.ts, sprites.ts, dialogueBox.ts, audioEngine.ts, GbaStageCanvas.tsx"
    )
    tree_box = Table([[Paragraph(tree_text, ST["code"])]], colWidths=[499])
    tree_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_CARD),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    s.append(tree_box)
    s.append(Spacer(1, 6))

    s.append(Paragraph("6.2 Roles Detailles des Fichiers Cles (Backend & Frontend)", ST["h2"]))
    s.append(make_table(
        ["Fichier / Module", "Responsabilite Exacte"],
        [
            ["backend/app/services/\nllm_client.py", "Client unifie LLM texte (chat_text/chat_json avec reparation LaTeX JSON), VLM (describe_image), et Audio-LLM natif (chat_audio/chat_audio_json routant /api/chat think=False sur Ollama ou input_audio en Cloud)."],
            ["backend/app/pipeline/\nstage1_perception/documents.py", "Extracteurs PDF (PyMuPDF avec reparation mots/LaTeX et accents NFC), PPTX (slides+notes), DOCX et TXT."],
            ["backend/app/pipeline/\nstage1_perception/audio_video.py", "Demuxage FFmpeg 16 kHz mono PCM16, decoupage pause-aligne <=28 s, perception native Gemma 4 E2B (sans Whisper), diarisation acoustique KMeans et keyframes OpenCV HSV."],
            ["backend/app/pipeline/\nstage1_perception/visual_ocr.py", "RapidOCR (detection boites englobantes) combine a Qwen2.5-VL pour l'analyse de schemas et equations."],
            ["backend/app/pipeline/\nstage2_fusion/*", "Coeur R&D : BGE-M3 embeddings, noyau d'alignement A_ij, clustering agglomeratif pondere R(u), detection contradictions NLI mDeBERTa, calcul PageRank et importance."],
            ["backend/app/pipeline/\nstage3_knowledge/graph_builder.py", "Filtrage bruit/biblio, echantillonnage uniforme, extraction concepts Qwen + repli deterministe, graphe DAG NetworkX."],
            ["backend/app/pipeline/\nstage4_agents/*", "Planner (budget 145 mots/min), Writer (continuation multi-tours + prefixe KV cache + verrouillage langue), Critic (batched BGE-M3 + mDeBERTa + symbolique + <= 2 regens)."],
            ["backend/app/rag/\nask_podcast.py", "RAG Multimodal Texte & Voix Native (1-passe vs 2-passes Audio->KG->RAG->Audio) + verification Critic + reponse vocale Edge-TTS."],
            ["frontend/src/pages/\nWorkspacePage.tsx", "Gestion des cours, upload multimodal multi-fichiers, notes rapides, config langue/duree/voix et estimateur calibre de temps d'attente."],
            ["frontend/src/components/\nAskPodcastSidebar.tsx", "Interface Texte + Micro MediaRecorder (jauge RMS en direct) + Upload Audio + lecture question/reponse vocale + citations cliquables."],
            ["frontend/src/gba/*", "Rendu authentique GBA 240x160 : palette 15-bit (palette.ts), salle de classe 16x16 (tilemap.ts), sprites Prof/Etudiant (sprites.ts), texte typewriter RTL/LTR (dialogueBox.ts), lip-sync Web Audio (audioEngine.ts)."],
        ],
        col_widths=[172, 327],
        mono_cols=[0],
    ))

    # =======================================================================
    # CHAPITRE 7 : EVALUATION QUANTITATIVE, BENCHMARKS & ABLATIONS
    # =======================================================================
    s.extend(chapter_heading("7", "Evaluation Quantitative, Benchmarks Reels & Etudes d'Ablation", Paragraph("7.1 Donnees Reelles Enregistrees dans la Base SQLite (data/educast.db)", ST["h2"])))
    s.append(make_table(
        ["Episode ID", "Cours Source (Unites Stage 1)", "Langue / Duree", "Tours", "Ground.", "Citations", "Compr.", "Timings Cles Mesures"],
        [
            ["ep_313b1296e7", "probabilities (PDF Chap4 Vecteurs Gaussiens, 24 unites)", "FR • 431,5 s\n(7 min 11 s)", "31", "70,3 %", "58,1 %", "2,73 %", "S1: 0,15 s | S2: 53,7 s | S3: 170,0 s | S4: 1427,7 s | S5: 32,8 s"],
            ["ep_21a8b3fdaf", "probabilities (avec cache S2/S3 active)", "EN • 202,0 s\n(3 min 22 s)", "14", "55,5 %", "42,9 %", "2,73 %", "S1: 0,20 s | S2+3 Cache: 0,19 s | S4: 138,7 s | S5: 36,2 s"],
            ["ep_24da2600c9", "deepfakes (PDF Rapport Deepfakes, 43 unites)", "FR • 155,4 s\n(2 min 35 s)", "12", "69,4 %", "41,7 %", "1,04 %", "S1: 3,28 s | S2: 62,4 s | S3: 198,3 s | S4: 507,0 s | S5: 79,2 s"],
        ],
        col_widths=[68, 88, 58, 34, 46, 48, 44, 113],
        mono_cols=[0],
    ))

    s.append(Spacer(1, 4))
    s.append(Paragraph("7.2 Benchmarks de Latence Apres Optimisations & Tests Automatises", ST["h2"]))
    s.append(bullet("<b>Episode 3 min FR (benchmark propre a chaud apres cache Stage 2/3 et Critic optimise)</b> : Duree totale mesuree = <b>164,32 s</b> (vs 328,02 s lors d'une premiere generation sans cache Stage 2/3). L'etape Stage 5 Edge-TTS parallele (4 flux) ne prend que <b>9,98 s</b>, et Stage 1 PDF <b>0,13 s</b> (<b>0</b> derive vers l'anglais observee)."))
    s.append(bullet("<b>Inference Audio Native Gemma 4 E2B (sans Whisper)</b> : Une fois chargee en memoire hybride (19/36 couches GPU + RAM), la comprehension vocale native repond en <b>1,24 s a 9,91 s</b> (a ~34-52 tokens/s). En revanche, le chargement initial a froid depuis le disque dur F:\\ apres evacuation de Qwen 2.5 3B prend <b>~257 s</b> et peut depasser le timeout de 420 s sous forte contention RAM/HDD."))
    s.append(bullet("<b>Validation Automatisee Complete (pytest)</b> : <b>8/8 tests passes</b> couvrant la perception PDF/OCR reelle, Stage 1 audio natif Gemma 4 E2B sur fichier WAV reel, l'endpoint E2E <code>/api/rag/ask-voice</code> avec verification Critic et audio TTS, la fusion Stage 2 (deduplication + alignement + contradiction NLI), le cassage de cycles DAG Stage 3, l'ecart Critic entre tour ancre et tour hallucine, la synthese TTS Stage 5 et le smoke test API."))

    s.append(Paragraph("7.3 Protocole des 3 Etudes d'Ablation (evaluation/run_ablations.py)", ST["h2"]))
    s.append(make_table(
        ["Ablation", "Configuration Comparee", "Metrique Mesuree", "Enseignement Attendu"],
        [
            ["1. Fusion vs Concatenation Naive", "enable_fusion = False vs True", "Taux de compression token & reduction d'unites", "Elimine les doublons inter-sources tout en gardant les details nouveaux."],
            ["2. Sans Critic vs Avec Critic", "enable_critic = False vs True", "Groundedness moyen & taux d'affirmations non supportees", "La boucle Critic detecte les derives numeriques/NLI et declenche <= 2 regens."],
            ["3. Ordre Brut vs DAG Prerequis", "enable_dag_planner = False vs True", "DAG Prerequisite Violation Rate", "Respect strict de l'ordre fondations -> mecanismes -> exemples -> synthese."],
        ],
        col_widths=[108, 118, 128, 145],
    ))

    # =======================================================================
    # CHAPITRE 8 : PREPARATION A LA SOUTENANCE — 20 QUESTIONS DU JURY
    # =======================================================================
    chap8_intro = para(
        "Ce chapitre rassemble les 20 questions les plus probables (architecture, multimodalite, choix des modeles, mathematiques R&D, "
        "API vs local, materiel et limites) accompagnees de reponses precises et directement appuyees sur le code verifie.",
    )
    s.extend(chapter_heading("8", "Preparation a la Soutenance : 20 Questions Probables du Jury", chap8_intro))

    qas = [
        ("Pourquoi ne pas avoir utilise un seul grand modele multimodal (type GPT-4o ou Gemini) au lieu de 5-6 briques ?",
         "Un modele Cloud monolithique coute cher, envoie des documents prives vers l'exterieur et melange generation et verification sans garde-fou mathematique independant. Notre architecture modulaire s'execute 100 % localement sur 4 Go de VRAM en confiant chaque tache au modele optimal (Qwen 2.5 3B pour le JSON/dialogue rapide, Gemma 4 E2B pour l'audio natif, BGE-M3 et mDeBERTa-XNLI pour le controle deterministe), tout en restant compatible Cloud via .env.",
         "Mettez en avant la separation stricte entre Modeles Fondation et Contributions R&D (Stages 2, 3, 4)."),
        ("Pourquoi avez-vous supprime Whisper et comment prouver que votre Voice RAG est vraiment multimodal ?",
         "Whisper est un modele ASR qui convertit la voix en texte avant meme que le LLM ne voie la requete : le LLM ne percoit alors que du texte, perdant l'intonation, les pauses et la chaine directe signal->raisonnement. Nous l'avons totalement retire (0 reference dans le code et venv desinstalle) au profit de Google Gemma 4 E2B, dont l'encodeur Conformer USM (305M parametres) projette directement les trames Mel 16 kHz dans l'espace latent du LLM en meme temps que les preuves textuelles.",
         "Precisez que le WAV brut 16 kHz mono entre tel quel dans /api/chat (Gemma 4) sans transcription prealable."),
        ("Pourquoi choisir Gemma 4 E2B plutot que Gemma 3n E2B ou Qwen2.5-Omni-3B ?",
         "Sur notre machine cible (4 Go VRAM, 11,4 Go RAM), gemma3n:e2b pese 7,3 Go (ce qui entrainerait un fort swap CPU), et Qwen2.5-Omni-3B n'est ni disponible en GGUF Ollama standard ni executable en PyTorch FP16 sur 4 Go. Gemma 4 E2B (4,6 Go, 2,3B parametres actifs via PLE) utilise un encodeur USM Conformer sans Whisper et charge 19/36 couches sur la GTX 1650 Ti en atteignant 34-52 tokens/s a chaud.",
         "Mentionnez la decouverte technique cle lors de nos tests : sur Ollama 0.40.16, l'endpoint OpenAI /v1/chat/completions ignore think=False alors que /api/chat le respecte et divise la latence."),
        ("Si Gemma 4 E2B sait lire du texte, de l'image et de l'audio, pourquoi garder Qwen 2.5 3B et Qwen2.5-VL 3B ?",
         "Gemma 4 E2B pese 4,6 Go : sur GTX 1650 Ti (4 Go VRAM), presque la moitie des couches deborde en RAM systeme. A l'inverse, Qwen 2.5 3B ne pese que 1,9 Go, tient 100 % dans les 4 Go de VRAM GPU et genere tout le script dialogue (plusieurs milliers de tokens) a ~43 tok/s sans contention memoire. Quant a Qwen2.5-VL 3B couple a RapidOCR, il est eprouve pour extraire des equations LaTeX et boites englobantes exactes.",
         "Montrez l'arbitrage ingenieur : specialise GPU 100 % resident pour les boucles longues, modele hybride a la demande pour l'audio."),
        ("Pourquoi combiner RapidOCR et Qwen2.5-VL 3B pour les images et slides ?",
         "Un VLM seul peut paraphraser ou oublier une lettre dans un schema complexe et ne fournit pas de coordonnees pixel fiables. RapidOCR (PaddleOCR ONNX) detecte deterministement les zones de texte et leurs bounding boxes, puis transmet ce contexte ocr_hint a Qwen2.5-VL qui explique la structure visuelle du diagramme et formate les formules en LaTeX.",
         "Cite les pointeurs ProvenancePointer : bounding_box + keyframe_path dans le Source Drawer."),
        ("Comment garantissez-vous qu'un fait cite dans le podcast ne soit pas invente par le LLM ?",
         "D'abord, le Writer ne recoit que des extraits indexes par Source/Page (Stage 2+3). Ensuite, le Critic Agent (Stage 4) decompose chaque tour en affirmations atomiques et calcule un score G(t) combinant 55 % NLI (mDeBERTa-XNLI), 25 % similarite dense (BGE-M3) et 20 % fidelite symbolique exacte sur les nombres et commandes LaTeX. En dessous de 0,75 ou en cas de contradiction >= 0,50, le tour est automatiquement regenere jusqu'a 2 fois.",
         "Rappelez l'equation de G(t) = 0.60 * mean(g) + 0.40 * min(g) : le terme min(g) empeche qu'une seule phrase fausse soit masquee par la moyenne."),
        ("Pourquoi utiliser mDeBERTa-XNLI pour le Critic au lieu de demander au LLM (Qwen) d'evaluer ses propres phrases ?",
         "L'auto-evaluation LLM (« LLM-as-a-Judge ») est lente, non deterministe et souffre de biais d'auto-confirmation. mDeBERTa-v3-base-mnli-xnli est un modele encodeur croise entraine specifiquement sur la tache NLI (Entailment / Neutral / Contradiction) dans plus de 100 langues dont EN/FR/AR. De plus, l'ajout de la composante symbolique S_sym garantit un controle strict des chiffres et parametres mathematiques.",
         "Soulignez qu'il est execute en batch unique (<= 20 paires NLI/episode, max_length=224) en ~25 s sur CPU."),
        ("Expliquez comment fonctionne l'alignement cross-modal en Stage 2 entre une video et des diapositives.",
         "Nous calculons une matrice d'affinite hybride A_ij = 0.60*cos_semantique + 0.25*K_prox + 0.15*Jaccard_lexical. Quand l'audio et l'image proviennent de la meme video, K_prox est un noyau gaussien temporel (sigma_t = 25 s) qui privilegie les keyframes contemporaines du discours ; sur des sources differentes (audio + PDF externe), il utilise l'avancement relatif normalise (sigma_s = 0.15).",
         "Si A_ij >= 0.58, la provenance visuelle exacte est fusionnee au cluster oral dans AlignedVisualAnchor."),
        ("Comment evitez-vous les cycles infinis ou les sauts pedagogiques dans le Knowledge Graph ?",
         "Les prerequis extraits par un LLM 3B peuvent parfois former une boucle logique (A prerequis de B et B prerequis de A). Stage 3 construit un graphe oriente avec NetworkX, detecte les cycles simples et casse deterministement l'arete de plus faible poids avant d'appliquer un tri topologique oriente par le niveau de difficulte croissant des concepts.",
         "Ajoutez le mecanisme de robustesse : si le LLM tronque son JSON sur un PDF dense, _build_deterministic_concepts_from_clusters garantit l'extraction reelle du cours."),
        ("Qu'avez-vous fait pour resoudre le probleme des PDF mathematiques ou bilingues (ex. derive linguistique ou duree trop courte) ?",
         "Nous avons corrige trois bugs reels observes sur des cours universitaires : (1) normalisation Unicode NFD->NFC et restauration des espaces autour des glyphes LaTeX dans documents.py ; (2) budget explicite calibre a 145 mots/min + boucle de continuation multi-tours dans writer.py pour atteindre les vraies durees (ex. 7 min 11 s sur 31 tours au lieu de 30 s) ; (3) verrouillage strict de langue LANG_INSTRUCTIONS et nettoyage LaTeX/SSML avant TTS.",
         "Citer une vraie experience terrain (le PDF Chap4 Proba Vecteurs Gaussiens) rassure enormement un jury."),
        ("Comment la plateforme gere-t-elle la memoire avec seulement 4 Go de VRAM et 11,4 Go de RAM ?",
         "Par orchestration sequentielle stricte : OLLAMA_MAX_LOADED_MODELS=1 force Ollama a ne garder qu'un seul modele GPU/hybride a la fois (Qwen 2.5 3B en VRAM pour le texte, VLM avec keep_alive=10s, Gemma 4 E2B pour l'audio). Cote Python, BGE-M3 et mDeBERTa restent en cache RAM CPU (model_lifecycle.py) avec HF_HUB_OFFLINE=1 pour supprimer tout rechargement disque inutile.",
         "Soyez transparent sur la limite liee au disque dur mecanique F:\\ lors du premier switch vers Gemma 4 E2B (~4 min a froid vs <10 s a chaud)."),
        ("Qu'est-ce qui tombe en panne si on coupe completement Internet ?",
         "Tout le coeur IA reste 100 % fonctionnel hors-ligne : perception PDF/PPTX/DOCX/Images/Audio/Video, fusion BGE-M3, contradictions NLI, Knowledge Graph Qwen, generation de script, Critic Stage 4, RAG Texte & Voix Gemma 4 E2B et lecteur Canvas GBA. Seul Edge-TTS (Stage 5 et reponse vocale Tuteur) necessite Internet car il appelle le service neural gratuit Microsoft.",
         "Mentionnez que config.py prevoit TTS_PROVIDER pour brancher un TTS local hors-ligne (ex. Piper ou XTTS-v2 sur serveur plus dote) sans changer le pipeline."),
        ("Comment basculer d'Ollama local vers une API Cloud (NVIDIA NIM / OpenAI) pour la mise en production ?",
         "Grace a l'abstraction dans llm_client.py, toutes les requetes texte, vision et audio passent par des parametres .env (LLM_BASE_URL, VLM_BASE_URL, AUDIO_LLM_BASE_URL et cles associees). Il suffit de renseigner l'URL et la cle API Cloud dans .env ; chat_audio commute meme automatiquement vers le schema standard input_audio OpenAI.",
         "C'est un argument majeur de scalabilite : prototype souverain a cout zero sur portable, deploiement Cloud immediat en un fichier .env."),
        ("Comment fonctionne concretement votre Voice RAG lorsque le cours contient 40+ unites ?",
         "Envoyer tout le cours avec l'audio depasserait la fenetre de contexte efficace. Quand le cours depasse 8 clusters ou 6000 caracteres, nous utilisons une architecture en 2 passes : d'abord Gemma 4 E2B ecoute l'audio brut et le catalogue compact des concepts Stage 3 pour router vers les bons concept_id et generer un intent semantique ; puis ChromaDB (BGE-M3) + les clusters lies remontent les 6 meilleures preuves, re-injectees avec le WAV brut dans Gemma 4 E2B.",
         "Soulignez que l'audio brut est present dans les deux passes : ce n'est jamais du simple texte STT."),
        ("Pourquoi un rendu 16-bit Game Boy Advance 240x160 plutot qu'un avatar 3D ou une video generee par IA ?",
         "Un modele de generation video type SadTalker/Wav2Lip consomme beaucoup de VRAM, produit souvent des artefacts et rallonge fortement la generation. Notre moteur Canvas GBA HTML5 240x160 ne pese que quelques kilooctets de TypeScript, tourne a 12 FPS sur n'importe quel navigateur avec synchronisation labiale exacte par amplitude RMS (Web Audio AnalyserNode) et offre une identite visuelle memorable et engageante.",
         "Expliquez que le canvas rend les dialogues multilingues (y compris Arabe RTL) en temps reel sans aucun rendu video serveur."),
        ("Comment est calculee la precision de tracabilite et le taux d'affirmations non supportees dans le Dashboard ?",
         "Dans stage6_sync/manifest.py, chaque episode enregistre mean_groundedness_score (moyenne des G(t) sur les tours factuels), unsupported_claim_rate (proportion d'affirmations avec g < 0.65 ou contradiction >= 0.50), citation_traceability_precision (proportion de tours cites dont G(t) >= 0.70), compression_ratio (ratio clusters fusionnes / unites brutes) et dag_prerequisite_violation_rate.",
         "Les chiffres exacts sont consultables en direct dans l'onglet Library & Eval et reproductibles via evaluation/run_ablations.py."),
        ("Pourquoi utiliser Edge-TTS plutot que Coqui XTTS-v2 ou ElevenLabs ?",
         "XTTS-v2 exige ~2-3 Go de VRAM GPU supplementaires, ce qui entrerait en collision memoire avec Ollama sur notre GPU de 4 Go, tout en etant plus lent sur CPU. ElevenLabs est payant et limite en volume. Edge-TTS produit des voix neuronales expressives EN/FR/AR sans cle API, parallelisees sur 4 flux (~10 s pour un episode de 3 min) avec controle de debit/tonalite.",
         "Mentionnez la couche de robustesse ajoutee dans synthesizer.py : nettoyage LaTeX/SSML et 3 niveaux de repli voice/prosody."),
        ("Que se passe-t-il si deux sources uploadées se contredisent (ex. un cours et des notes etudiantes) ?",
         "Stage 2 detecte la paire inter-sources via cosinus [0.62..0.96] puis evalue NLI dans les deux sens. Si P(contradiction) >= 0.70, une ContradictionFlag est attachee au cluster et transmise au ConceptNode Stage 3 (contradiction_notes). Lors de l'ecriture, le Professeur et l'Etudiant signalent explicitement l'ecart pedagogique au lieu d'ignorer silencieusement une des sources.",
         "Verifie automatiquement par le test unitaire test_stage2_fusion_dedup_alignment_and_contradiction."),
        ("Quelles sont les limites actuelles connues de votre systeme ?",
         "Nous identifions trois limites transparentes : (1) le basculement a froid entre Qwen 2.5 3B et Gemma 4 E2B sur un disque dur mecanique (HDD) et 4 Go VRAM reste lent (~4 min lors du premier swap vs <10 s une fois en memoire) ; (2) le Critic optimise limite l'evaluation NLI a 20 paires/episode pour garder une latence raisonnable sur CPU ; (3) Edge-TTS depend d'une connexion reseau.",
         "Assumer ces limites avec chiffres exacts et solutions (SSD, GPU 8-16 Go, TTS local optionnel) renforce votre credibilite."),
        ("Quelles perspectives d'evolution envisagez-vous pour une V2 industrielle ?",
         "Trois axes directs : (1) Deploiement sur GPU >= 16 Go VRAM ou SSD NVMe pour maintenir simultanement Qwen et Gemma 4 E2B chauds sans aucun temps de chargement (< 3 s en vocal) ; (2) Integration d'un moteur TTS local type Piper/Kokoro pour un mode 100 % offline total ; (3) Quiz interactifs generes depuis le Knowledge Graph DAG et export SCORM/LTI pour plateformes LMS universitaires.",
         "Concluez sur le fait que l'architecture decouplee en .env et stages modulaires est deja prete pour ces trois evolutions."),
    ]
    for i, (q, a, tip) in enumerate(qas, start=1):
        s.append(qa_card(i, q, a, tip))

    return s


# ---------------------------------------------------------------------------
# Assemblage et Generation du PDF
# ---------------------------------------------------------------------------
def main() -> None:
    register_fonts()
    global ST
    ST = build_styles()

    w, h = A4
    margin_l = 17 * mm
    margin_r = 17 * mm
    usable_w = w - margin_l - margin_r  # ~499pt

    doc = BaseDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=margin_l,
        rightMargin=margin_r,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="EduCast AI — Rapport Technique Complet & Guide de Soutenance",
        author="EduCast AI Engineering",
        subject="Architecture Multimodale Agentique 6 Etapes & Voice RAG Natif Sans Whisper",
    )

    cover_frame = Frame(
        margin_l,
        16 * mm,
        usable_w,
        h - 34 * mm,
        leftPadding=0,
        rightPadding=0,
        topPadding=4 * mm,
        bottomPadding=0,
        id="cover_frame",
    )
    body_frame = Frame(
        margin_l,
        17 * mm,
        usable_w,
        h - 36 * mm,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="body_frame",
    )

    doc.addPageTemplates([
        PageTemplate(id="CoverTemplate", frames=[cover_frame], onPage=_on_cover_page),
        PageTemplate(id="BodyTemplate", frames=[body_frame], onPage=_on_body_page),
    ])

    story = build_story()
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF_GENERATED: {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
