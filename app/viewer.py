"""
app/viewer.py — owned by C
Render a PDF page as PNG bytes using PyMuPDF.
"""

from __future__ import annotations
import fitz  # PyMuPDF
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def render_page(
    pdf_file: str,
    pdf_page: int,
    highlight: str | None = None,
    clip: tuple[float, float, float, float] | None = None,
    dpi: int = 110,
) -> bytes:
    """
    Render a PDF page as PNG bytes.

    Args:
        pdf_file:  basename of the PDF, e.g. "HCLTech_26.pdf"
        pdf_page:  1-based page number
        highlight: text string to highlight (search_for + annotate)
        clip:      (x0, y0, x1, y1) in points to render only a region
        dpi:       render resolution (default 110)

    Returns:
        PNG bytes. If highlight text not found, renders whole page with a note.
    """
    pdf_path = config.PDF_DIR / pdf_file
    doc = fitz.open(str(pdf_path))

    page_idx = max(0, pdf_page - 1)
    page = doc[page_idx]

    highlight_found = True
    if highlight:
        rects = page.search_for(highlight)
        if rects:
            for rect in rects:
                annot = page.add_highlight_annot(rect)
                annot.update()
        else:
            highlight_found = False

    mat = fitz.Matrix(dpi / 72, dpi / 72)

    if clip:
        clip_rect = fitz.Rect(*clip)
        pix = page.get_pixmap(matrix=mat, clip=clip_rect)
    else:
        pix = page.get_pixmap(matrix=mat)

    png_bytes = pix.tobytes("png")
    doc.close()

    if highlight and not highlight_found:
        # caller should show note "exact text not located on page"
        pass

    return png_bytes, highlight_found
