"""PDF ingestion and content extraction for the Transformer paper.

Loads the "Attention Is All You Need" PDF and extracts, per page:

- body text (footers, headings, captions and table cell text excluded)
- heading structure (numbered sections/subsections plus unnumbered ones such
  as Abstract, References and the appendix heading)
- tables (structured headers/rows/cells detected from ruling lines plus a
  plain-text rendering)
- figures (raster images and vector-drawn attention heatmaps, rendered to PNG)

Results are written under ``data/extracted/``:

    data/extracted/metadata/extraction.json   provenance + manifest
    data/extracted/images/page_XX_figure_YY.png

The extraction relies on PyMuPDF only. pdfplumber is intentionally not used
because it crashes on this particular PDF (pdfminer "seek of closed file").

Implementation notes
--------------------
Tables are located from their horizontal ruling lines (thin, wide vector
strokes). Pages 6, 8, 9 and 10 each contain a group of at least two such
rules within 80pt of each other; the attention heatmaps (pages 13-15) are
drawn as small filled rectangles and produce no long rules, so they are never
mistaken for tables.

Rows are clustered by the top coordinate of each text span (tolerance 4.5pt),
which cleanly separates the ~11pt row pitch while keeping superscripts in the
same row. Cells within a row are spans separated by more than 8pt; fragments
touching inside a cell are joined directly, and a real word gap inserts a
space. Column boundaries are recovered by clustering the midpoints between
adjacent cells across all rows (tolerance 20pt, at least two contributing
rows).

Page 6 carries several overlaid copies of its content stream, so
``get_text("words")`` returns duplicated, interleaved garbage there. Table
cells are therefore read from the raw per-character stream and exact-duplicate
spans are dropped, which recovers the visible text on every page.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pymupdf

# ---------------------------------------------------------------------------
# Tunable extraction constants (derived from inspecting 1706.03762v7.pdf)
# ---------------------------------------------------------------------------

#: Lines with a top coordinate below this value are page-number footers.
FOOTER_Y_THRESHOLD = 730.0
#: A horizontal "table rule" is a vector stroke at least this wide ...
TABLE_RULE_MIN_WIDTH = 25.0
#: ... and no thicker than this.
TABLE_RULE_MAX_HEIGHT = 2.5
#: Two rule groups closer than this are considered part of one table.
TABLE_RULE_MAX_GAP = 80.0
#: Words closer than this in y belong to the same table row.
ROW_TOLERANCE = 4.5
#: Spans closer than this in x belong to the same table cell.
CELL_GAP_THRESHOLD = 8.0
#: A gap between spans larger than this is a real space inside a cell.
SPACE_GAP = 1.0
#: Column boundary candidates within this distance cluster together.
COLUMN_CLUSTER_TOLERANCE = 20.0
#: A column boundary must be implied by cells in at least this many rows.
COLUMN_MIN_SUPPORT = 2
#: Sparse rows (fewer cells than this) are ignored when recovering columns:
#: their midpoints fall between non-adjacent columns and shift the clusters.
COLUMN_MIN_CELLS = 3
#: Only keep column boundaries at least this far apart.
COLUMN_MIN_SEPARATION = 10.0
#: Lines with a size at least this are level-1 (section) headings.
HEADING_LEVEL_1_SIZE = 11.5
#: Page 1 content above this y is the title/authors block, not headings.
TITLE_BLOCK_Y = 370.0
#: Unnumbered headings that appear in the paper.
UNNUMBERED_HEADINGS = frozenset(
    {"Abstract", "References", "Attention Visualizations", "Acknowledgements"}
)
#: DPI used when rendering figure regions.
FIGURE_RENDER_DPI = 200.0
#: Padding (pt) added around figure regions when rendering.
FIGURE_PADDING = 4.0

_SECTION_NUMBER_RE = re.compile(r"^\d+(\.\d+)*$")
_CAPTION_RE = re.compile(r"^(Table|Figure)\s+(\d+):\s*(.*)", re.DOTALL)
_GROUP_LABEL_RE = re.compile(r"^\([A-Z]\)$")


class PDFExtractionError(RuntimeError):
    """Raised when the PDF cannot be loaded or extracted."""


@dataclass
class Line:
    """A single visual text line on a page."""

    y0: float
    x0: float
    x1: float
    text: str
    bold: bool
    size: float
    font: str
    bbox: tuple[float, float, float, float]


@dataclass
class Caption:
    """A Table/Figure caption found on a page."""

    kind: str  # "Table" or "Figure"
    number: str  # e.g. "Figure 1"
    text: str  # number + full caption body
    page: int  # 1-based page number
    y0: float
    x0: float
    bbox: tuple[float, float, float, float]


@dataclass
class TableRegion:
    """A detected table, bounded by ruling lines."""

    y_top: float
    y_bot: float
    x_left: float
    x_right: float
    rules: list[float] = field(default_factory=list)
    rule_spans: list[tuple[float, float, float]] = field(default_factory=list)


class PDFExtractor:
    """Extract text, headings, tables and figures from the paper PDF."""

    def __init__(self, pdf_path: str | Path) -> None:
        self.pdf_path = Path(pdf_path)
        try:
            self.doc = pymupdf.open(str(self.pdf_path))
        except Exception as exc:  # noqa: BLE001 - surface load failures
            raise PDFExtractionError(
                f"Failed to open PDF '{self.pdf_path}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self) -> dict[str, Any]:
        """Extract everything and return the manifest structure.

        No files are written by this method; call :meth:`save` to persist the
        manifest and rendered figure images.
        """
        document = self._document_metadata()
        pages = []
        headings: list[dict[str, Any]] = []
        tables: list[dict[str, Any]] = []
        figures: list[dict[str, Any]] = []

        for page_no in range(len(self.doc)):
            page = self.doc[page_no]
            lines = self._page_lines(page)
            regions = self._table_regions(page)
            captions = self._captions(page, page_no + 1, lines, regions)
            table_regions = [r for r in regions if len(r.rules) >= 2]

            page_headings = self._detect_headings(lines, table_regions, page_no + 1)
            page_tables = self._extract_tables(
                page, page_no + 1, table_regions, captions
            )
            page_figures = self._extract_figures(
                page, page_no + 1, captions, table_regions, lines, headings
            )
            page_text = self._body_text(lines, table_regions, captions)

            headings.extend(page_headings)
            tables.extend(page_tables)
            figures.extend(page_figures)

            pages.append(
                {
                    "page": page_no + 1,
                    "text": page_text,
                    "headings": page_headings,
                }
            )

        return {
            "schema_version": 1,
            "source_pdf": str(self.pdf_path),
            "source_name": self.pdf_path.name,
            "generated_at": _now_iso(),
            "document": document,
            "pages": pages,
            "headings": headings,
            "tables": tables,
            "figures": figures,
        }

    def save(self, output_dir: str | Path, manifest: dict[str, Any]) -> None:
        """Write the manifest JSON and render every figure to PNG."""
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        metadata_dir = output_dir / "metadata"
        images_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        for figure in manifest["figures"]:
            rel_path = figure.get("image_path")
            if not rel_path:
                continue
            out_path = images_dir / Path(rel_path).name
            self._render_figure(figure, out_path)
            figure["image_path"] = str(images_dir / Path(rel_path).name)

        manifest_path = metadata_dir / "extraction.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Document / page helpers
    # ------------------------------------------------------------------

    def _document_metadata(self) -> dict[str, Any]:
        page = self.doc[0]
        title = ""
        author_lines: list[str] = []
        for line in self._page_lines(page):
            if line.y0 >= TITLE_BLOCK_Y:
                break
            if line.size >= 15.0:
                title = line.text
        for line in self._page_lines(page):
            if 200.0 <= line.y0 <= TITLE_BLOCK_Y and line.size < 15.0:
                author_lines.append(line.text)
        authors = [a for a in author_lines if a and not a.isdigit()]
        return {
            "title": title or "Attention Is All You Need",
            "authors": authors,
            "page_count": len(self.doc),
        }

    @staticmethod
    def _page_lines(page: pymupdf.Page) -> list[Line]:
        """Return visual text lines, in reading order, excluding footers."""
        lines: list[Line] = []
        raw = page.get_text("dict")
        for block in raw.get("blocks", []):
            if block.get("type") != 0:  # skip image blocks
                continue
            for line_dict in block["lines"]:
                line = _line_from_dict(line_dict)
                if line.y0 > FOOTER_Y_THRESHOLD and line.text.strip().isdigit():
                    continue  # page-number footer
                lines.append(line)
        lines.sort(key=lambda ln: (round(ln.y0 / 5.0) * 5, ln.x0))
        return lines

    @staticmethod
    def _h_rules(page: pymupdf.Page) -> list[tuple[float, float, float, float]]:
        rules: list[tuple[float, float, float, float]] = []
        for drawing in page.get_drawings():
            rect = drawing["rect"]
            w, h = rect[2] - rect[0], rect[3] - rect[1]
            if h < TABLE_RULE_MAX_HEIGHT and w >= TABLE_RULE_MIN_WIDTH:
                rules.append((rect[0], rect[1], rect[2], rect[3]))
        return rules

    @staticmethod
    def _table_regions(page: pymupdf.Page) -> list[TableRegion]:
        rules = PDFExtractor._h_rules(page)
        rules.sort(key=lambda r: r[1])
        if not rules:
            return []
        groups: list[list[tuple[float, float, float, float]]] = []
        current = [rules[0]]
        for rule in rules[1:]:
            if rule[1] - current[-1][1] <= TABLE_RULE_MAX_GAP:
                current.append(rule)
            else:
                groups.append(current)
                current = [rule]
        groups.append(current)

        regions: list[TableRegion] = []
        for group in groups:
            if len(group) < 2:
                continue  # isolated rules (title rules, stray lines) are ignored
            region = TableRegion(
                y_top=min(r[1] for r in group),
                y_bot=max(r[1] for r in group),
                x_left=min(r[0] for r in group),
                x_right=max(r[2] for r in group),
                rules=sorted({round(r[1], 1) for r in group}),
                rule_spans=sorted((r[0], r[1], r[2]) for r in group),
            )
            regions.append(region)
        return regions

    @staticmethod
    def _table_spans(
        page: pymupdf.Page, region: TableRegion
    ) -> list[tuple[float, float, float, float, str]]:
        """Return deduplicated text spans inside a table region.

        Some pages (notably page 6, Table 1) overlay several copies of their
        content stream, which makes ``get_text("words")`` return duplicated,
        interleaved garbage. Reading the raw character stream and dropping
        exact-duplicate spans recovers the visible text; on clean pages the
        dedup is a no-op.
        """
        spans: list[tuple[float, float, float, float, str]] = []
        raw = page.get_text("rawdict")
        for block in raw.get("blocks", []):
            if block.get("type") != 0:  # skip image blocks
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    x0, y0, x1, y1 = span["bbox"]
                    if not (
                        region.y_top - 2 <= y0 <= region.y_bot + 2
                        and region.x_left - 4 <= x0 <= region.x_right + 4
                    ):
                        continue
                    text = "".join(ch["c"] for ch in span.get("chars", []))
                    if not text.strip():
                        continue
                    spans.append(
                        (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2), text)
                    )
        spans.sort()
        deduped: list[tuple[float, float, float, float, str]] = []
        for span in spans:
            if not deduped or span != deduped[-1]:
                deduped.append(span)
        return deduped

    # ------------------------------------------------------------------
    # Captions
    # ------------------------------------------------------------------

    def _captions(
        self,
        page: pymupdf.Page,
        page_no: int,
        lines: list[Line],
        table_regions: list[TableRegion],
    ) -> list[Caption]:
        captions: list[Caption] = []
        ordered = sorted(lines, key=lambda ln: (ln.y0, ln.x0))
        for idx, line in enumerate(ordered):
            match = _CAPTION_RE.match(line.text.strip())
            if not match:
                continue
            kind, num, _body = match.groups()
            body = line.text.strip()
            bbox = line.bbox
            # Merge continuation lines (indented wrap of a long caption) but
            # stop at the table it introduces.
            prev_y = line.y0
            for cont in ordered[idx + 1 :]:
                if cont.y0 - prev_y > 16.0:
                    break
                if cont.x0 < line.x0 - 8.0:
                    break
                if _in_any_region(cont, table_regions):
                    break
                body = (body + " " + cont.text.strip()).strip()
                bbox = (
                    min(bbox[0], cont.bbox[0]),
                    bbox[1],
                    max(bbox[2], cont.bbox[2]),
                    max(bbox[3], cont.bbox[3]),
                )
                prev_y = cont.y0
            captions.append(
                Caption(
                    kind=kind,
                    number=f"{kind} {num}",
                    text=body,
                    page=page_no,
                    y0=line.y0,
                    x0=line.x0,
                    bbox=bbox,
                )
            )
        return captions

    # ------------------------------------------------------------------
    # Headings
    # ------------------------------------------------------------------

    def _detect_headings(
        self,
        lines: list[Line],
        table_regions: list[TableRegion],
        page_no: int,
    ) -> list[dict[str, Any]]:
        candidates = [
            ln
            for ln in lines
            if ln.bold
            and ln.text.strip()
            and not _in_any_region(ln, table_regions)
        ]
        if page_no == 1:
            candidates = [ln for ln in candidates if ln.y0 >= TITLE_BLOCK_Y]

        # Group bold lines sharing the same baseline (number + title).
        groups: list[list[Line]] = []
        ordered = sorted(candidates, key=lambda ln: (ln.y0, ln.x0))
        for line in ordered:
            for group in groups:
                if abs(group[0].y0 - line.y0) <= 3.0:
                    group.append(line)
                    break
            else:
                groups.append([line])

        headings: list[dict[str, Any]] = []
        for group in groups:
            group.sort(key=lambda ln: ln.x0)
            texts = [ln.text.strip() for ln in group if ln.text.strip()]
            if not texts:
                continue
            first = texts[0]
            joined = " ".join(texts)
            size = max(ln.size for ln in group)

            if _SECTION_NUMBER_RE.match(first) and len(texts) > 1:
                number, title = first, " ".join(texts[1:])
            elif joined in UNNUMBERED_HEADINGS:
                number, title = joined, joined
            else:
                continue  # bold run-in labels ("Encoder:", math, etc.)

            headings.append(
                {
                    "page": page_no,
                    "number": number,
                    "title": title,
                    "level": 1 if size >= HEADING_LEVEL_1_SIZE else 2,
                    "text": joined,
                    "y0": round(group[0].y0, 1),
                }
            )
        return headings

    # ------------------------------------------------------------------
    # Body text
    # ------------------------------------------------------------------

    def _body_text(
        self,
        lines: list[Line],
        table_regions: list[TableRegion],
        captions: list[Caption],
    ) -> str:
        keep: list[str] = []
        for line in lines:
            text = line.text.strip()
            if not text:
                continue
            if text.isdigit() and line.y0 > FOOTER_Y_THRESHOLD:
                continue
            if _CAPTION_RE.match(text):
                continue
            if _in_any_region(line, table_regions):
                continue
            keep.append(text)
        return "\n".join(keep)

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------

    def _extract_tables(
        self,
        page: pymupdf.Page,
        page_no: int,
        regions: list[TableRegion],
        captions: list[Caption],
    ) -> list[dict[str, Any]]:
        tables: list[dict[str, Any]] = []
        for region in regions:
            caption = _caption_above(captions, region.y_top, "Table")
            table = self._extract_table(page, page_no, region, caption)
            tables.append(table)
        return tables

    def _extract_table(
        self,
        page: pymupdf.Page,
        page_no: int,
        region: TableRegion,
        caption: Caption | None,
    ) -> dict[str, Any]:
        spans = self._table_spans(page, region)
        rows = _group_rows(spans, ROW_TOLERANCE)
        row_cells = [_merge_cells(row, CELL_GAP_THRESHOLD) for row in rows]

        boundaries = _column_boundaries(row_cells)
        boundaries = [
            b for b in boundaries if region.x_left + 5 < b < region.x_right - 5
        ]
        columns = [region.x_left, *boundaries, region.x_right]

        header_end_y = _header_end_y(region)
        header_rows = [
            cells for cells, row in zip(row_cells, rows) if _row_y(row) < header_end_y
        ] if header_end_y is not None else []
        data_rows = [
            (row, cells)
            for row, cells in zip(rows, row_cells)
            if header_end_y is None or _row_y(row) >= header_end_y
        ]

        groups = _detect_group_bands(region, rows, columns)
        rows_out: list[dict[str, Any]] = []
        for row, cells in data_rows:
            row_y = _row_y(row)
            group = ""
            # A group label (e.g. "(C)", "(E)") can share the row with its
            # first data cells; pull it out into the "group" field.
            stripped: list[tuple[float, float, float, float, str]] = []
            for cell in cells:
                if cell[2] < columns[1] and _GROUP_LABEL_RE.match(cell[4]):
                    group = cell[4][1]  # letter without parentheses
                else:
                    stripped.append(cell)
            cells_out = stripped
            if not cells_out:
                continue  # isolated group-label row ("(A)", "(B)", ...)
            if not group:
                group = _group_for_y(groups, row_y)
            rows_out.append(
                {"group": group, "cells": _align_cells(cells_out, columns)}
            )

        headers_out = [
            _align_cells(cells, columns) for cells in header_rows
        ]
        plain_text = _table_plain_text(caption, headers_out, rows_out)
        return {
            "id": f"table-{next(_table_id_counter)}",
            "page": page_no,
            "number": caption.number if caption else "",
            "caption": caption.text if caption else "",
            "headers": headers_out,
            "rows": rows_out,
            "text": plain_text,
            "bbox": [region.x_left, region.y_top, region.x_right, region.y_bot],
        }

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def _extract_figures(
        self,
        page: pymupdf.Page,
        page_no: int,
        captions: list[Caption],
        table_regions: list[TableRegion],
        lines: list[Line],
        known_headings: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        figure_captions = [c for c in captions if c.kind == "Figure"]
        if not figure_captions:
            return []

        raster_rects = [
            pymupdf.Rect(rect)
            for img in page.get_images(full=True)
            for rect in page.get_image_rects(img[0])
        ]
        draw_rects: list[pymupdf.Rect] = []
        for drawing in page.get_drawings():
            rect = pymupdf.Rect(drawing["rect"])
            if rect.height < TABLE_RULE_MAX_HEIGHT and rect.width >= TABLE_RULE_MIN_WIDTH:
                continue  # table rule
            if any(
                _rect_overlaps(rect, (r.x_left, r.y_top, r.x_right, r.y_bot))
                for r in table_regions
            ):
                continue
            draw_rects.append(rect)

        figures: list[dict[str, Any]] = []
        prev_boundary = 0.0
        for cap in sorted(figure_captions, key=lambda c: c.y0):
            content = [r for r in raster_rects + draw_rects if r.y0 >= prev_boundary - 2]
            content = [r for r in content if r.y0 < cap.y0 + 5]
            if not content:
                prev_boundary = cap.y0
                continue
            union = _union_rects(content)
            caption_y1 = cap.bbox[3]
            bbox = (
                union.x0 - FIGURE_PADDING,
                union.y0 - FIGURE_PADDING,
                union.x1 + FIGURE_PADDING,
                max(union.y1 + FIGURE_PADDING, caption_y1),
            )
            image_name = f"page_{page_no:02d}_figure_{len(figures) + 1:02d}.png"
            section = _section_for_heading(known_headings, page_no, cap.y0)
            snippet = _text_band(
                lines, union.y0 - 60, max(union.y1, cap.bbox[3]) + 40, limit=400
            )
            figures.append(
                {
                    "id": f"figure-{next(_figure_id_counter)}",
                    "page": page_no,
                    "number": cap.number,
                    "caption": cap.text,
                    "content_type": "figure",
                    "visual_type": _hint_visual_type(cap.number, page_no),
                    "bbox": [round(v, 1) for v in bbox],
                    "image_path": str(
                        Path("data") / "extracted" / "images" / image_name
                    ),
                    "context": {
                        "section": section,
                        "snippet": snippet,
                    },
                }
            )
            prev_boundary = cap.y0

        return figures

    def _render_figure(
        self, figure: dict[str, Any], out_path: Path
    ) -> None:
        page = self.doc[figure["page"] - 1]
        bbox = figure["bbox"]
        clip = pymupdf.Rect(bbox)
        matrix = pymupdf.Matrix(FIGURE_RENDER_DPI / 72.0, FIGURE_RENDER_DPI / 72.0)
        pix = page.get_pixmap(matrix=matrix, clip=clip)
        pix.save(str(out_path))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

_table_id_counter = iter(range(1, 1000))
_figure_id_counter = iter(range(1, 1000))


def _line_from_dict(line_dict: dict[str, Any]) -> Line:
    spans = line_dict["spans"]
    parts: list[str] = []
    prev_x1: float | None = None
    for span in spans:
        text = span["text"]
        if prev_x1 is not None and span["bbox"][0] - prev_x1 > 1.0:
            parts.append(" ")
        parts.append(text)
        prev_x1 = span["bbox"][2]
    text = "".join(parts).strip()
    bbox = tuple(line_dict["bbox"])  # type: ignore[arg-type]
    return Line(
        y0=bbox[1],
        x0=bbox[0],
        x1=bbox[2],
        text=text,
        bold=any("Medi" in s["font"] for s in spans),
        size=max(s["size"] for s in spans),
        font="|".join(sorted({s["font"] for s in spans})),
        bbox=bbox,
    )


def _in_any_region(line: Line, regions: Iterable[TableRegion]) -> bool:
    y0, x0 = line.y0, line.x0
    return any(
        r.y_top - 2 <= y0 <= r.y_bot + 2 and r.x_left - 4 <= x0 <= r.x_right + 4
        for r in regions
    )


def _rect_overlaps(rect: pymupdf.Rect, bbox: tuple[float, float, float, float]) -> bool:
    return not (
        rect.x1 < bbox[0]
        or rect.x0 > bbox[2]
        or rect.y1 < bbox[1]
        or rect.y0 > bbox[3]
    )


def _union_rects(rects: Iterable[pymupdf.Rect]) -> pymupdf.Rect:
    rects = list(rects)
    return pymupdf.Rect(
        min(r.x0 for r in rects),
        min(r.y0 for r in rects),
        max(r.x1 for r in rects),
        max(r.y1 for r in rects),
    )


def _group_rows(words: list[tuple[Any, ...]], tolerance: float) -> list[list[tuple[Any, ...]]]:
    ordered = sorted(words, key=lambda w: (w[1], w[0]))
    rows: list[list[tuple[Any, ...]]] = []
    for word in ordered:
        if rows and word[1] - rows[-1][-1][1] <= tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
    for row in rows:
        row.sort(key=lambda w: w[0])
    return rows


def _merge_cells(
    words: list[tuple[Any, ...]], gap: float
) -> list[tuple[float, float, float, float, str]]:
    cells: list[tuple[float, float, float, float, str]] = []
    for word in words:
        x0, y0, x1, y1, text = word[0], word[1], word[2], word[3], word[4]
        if cells and x0 - cells[-1][2] <= gap:
            prev = cells[-1]
            if x0 - prev[2] > SPACE_GAP:
                joined = f"{prev[4]} {text}".strip()
            else:
                joined = f"{prev[4]}{text}"
            cells[-1] = (
                prev[0],
                prev[1],
                x1,
                max(prev[3], y1),
                re.sub(r"\s+", " ", joined).strip(),
            )
        else:
            cells.append((x0, y0, x1, y1, text))
    return cells


def _row_y(row: list[tuple[Any, ...]]) -> float:
    return sum(w[1] for w in row) / len(row)


def _header_end_y(region: TableRegion) -> float | None:
    """Return the y of the rule that closes the table header, or None.

    The header block ends at the second full-width rule (top rule, then the
    rule below the header). Intermediate "sub-rules" that span only part of
    the table (e.g. Table 2's bold-numbered header cells) are ignored.
    """
    full_width = [
        y
        for x0, y, x1 in region.rule_spans
        if x0 <= region.x_left + 3 and x1 >= region.x_right - 3
    ]
    if len(full_width) >= 2:
        return full_width[1] - 5.0
    return None


def _column_boundaries(
    row_cells: list[list[tuple[float, float, float, float, str]]],
) -> list[float]:
    candidates: list[tuple[float, int]] = []
    dense = [cells for cells in row_cells if len(cells) >= COLUMN_MIN_CELLS]
    for row_index, cells in enumerate(dense):
        for i in range(len(cells) - 1):
            boundary = (cells[i][2] + cells[i + 1][0]) / 2.0
            candidates.append((boundary, row_index))
    candidates.sort()

    clusters: list[list[tuple[float, int]]] = []
    for candidate in candidates:
        if clusters and candidate[0] - clusters[-1][0][0] <= COLUMN_CLUSTER_TOLERANCE:
            clusters[-1].append(candidate)
        else:
            clusters.append([candidate])

    boundaries: list[float] = []
    for cluster in clusters:
        contributing_rows = {row_index for _, row_index in cluster}
        if len(contributing_rows) < COLUMN_MIN_SUPPORT:
            continue
        boundaries.append(sum(x for x, _ in cluster) / len(cluster))

    boundaries = sorted(boundaries)
    deduped: list[float] = []
    for boundary in boundaries:
        if not deduped or boundary - deduped[-1] >= COLUMN_MIN_SEPARATION:
            deduped.append(boundary)
    boundaries = deduped

    if dense:
        cell_centers = [(c[0] + c[2]) / 2.0 for cells in dense for c in cells]
        left = min(c[0] for cells in dense for c in cells)
        for _ in range(len(boundaries)):
            collapsed: list[float] = []
            for boundary in boundaries:
                prev = collapsed[-1] if collapsed else left
                if not any(prev <= center < boundary for center in cell_centers):
                    if collapsed:
                        collapsed[-1] = (collapsed[-1] + boundary) / 2.0
                        continue
                collapsed.append(boundary)
            if collapsed == boundaries:
                break
            boundaries = collapsed
    return boundaries


def _align_cells(
    cells: list[tuple[float, float, float, float, str]], columns: list[float]
) -> list[str]:
    column_centers = [
        (columns[i] + columns[i + 1]) / 2.0 for i in range(len(columns) - 1)
    ]
    aligned = [""] * len(column_centers)
    for cell in cells:
        center = (cell[0] + cell[2]) / 2.0
        col = min(range(len(column_centers)), key=lambda i: abs(column_centers[i] - center))
        aligned[col] = cell[4]
    return aligned


def _detect_group_bands(
    region: TableRegion,
    rows: list[list[tuple[Any, ...]]],
    columns: list[float],
) -> list[tuple[float, float, str]]:
    """Return (band_top, band_bottom, group_letter) for each rule band."""
    bands: list[tuple[float, float, str]] = []
    rule_ys = sorted(region.rules)
    if len(rule_ys) < 2:
        return bands
    for i in range(len(rule_ys) - 1):
        band_rows = [r for r in rows if rule_ys[i] <= _row_y(r) <= rule_ys[i + 1]]
        label = ""
        for row in band_rows:
            cells = _merge_cells(row, CELL_GAP_THRESHOLD)
            for cell in cells:
                if (
                    cell[2] < columns[1]
                    and _GROUP_LABEL_RE.match(cell[4])
                ):
                    label = cell[4][1]
        bands.append((rule_ys[i], rule_ys[i + 1], label))
    return bands


def _group_for_y(
    bands: list[tuple[float, float, str]], y: float
) -> str:
    best = ""
    best_dist = float("inf")
    for top, bottom, label in bands:
        if y < top:
            dist = top - y
        elif y > bottom:
            dist = y - bottom
        else:
            dist = 0.0
        if dist < best_dist:
            best_dist = dist
            best = label
    return best


def _table_plain_text(
    caption: Caption | None,
    headers: list[list[str]],
    rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    if caption:
        lines.append(caption.text)
    for header in headers:
        lines.append(" | ".join(cell or " " for cell in header))
    for row in rows:
        prefix = f"({row['group']}) " if row["group"] else ""
        lines.append(prefix + " | ".join(cell or " " for cell in row["cells"]))
    return "\n".join(lines)


def _caption_above(
    captions: list[Caption], y: float, kind: str
) -> Caption | None:
    above = [c for c in captions if c.kind == kind and c.y0 < y]
    if not above:
        return None
    return max(above, key=lambda c: c.y0)


def _section_for_heading(
    known_headings: list[dict[str, Any]], page_no: int, y: float
) -> str:
    candidates = [
        h
        for h in known_headings
        if h["page"] < page_no or (h["page"] == page_no and h["y0"] < y)
    ]
    if not candidates:
        return ""
    return max(candidates, key=lambda h: (h["page"], h["y0"]))["text"]


def _text_band(
    lines: list[Line], y_start: float, y_end: float, limit: int = 400
) -> str:
    """Return the page text between two y coordinates, capped at ``limit``.

    Unlike a pure above-the-figure snippet, this includes the paragraph that
    follows the figure/caption, which is usually the most informative context.
    """
    band = [
        ln.text.strip()
        for ln in lines
        if y_start <= ln.y0 <= y_end and ln.text.strip()
    ]
    joined = "\n".join(band)
    return joined[:limit].strip()


def _hint_visual_type(number: str, page_no: int) -> str:
    if number in ("Figure 1", "Figure 2"):
        return "diagram"
    if number in ("Figure 3", "Figure 4", "Figure 5"):
        return "attention_visualization"
    return "figure"


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
