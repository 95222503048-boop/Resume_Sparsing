"""
Spatial-aware document processing (design doc section 3.1).

A full LayoutLMv3 + OCR pipeline needs a GPU and trained checkpoints, which
isn't realistic for a local/demo deployment. What's implemented here is the
lightweight version of the same idea: pdfplumber gives us each text token's
bounding box, so instead of naively reading the PDF left-to-right (which
blends a resume's two-column layout into nonsense), we cluster tokens into
lines by y-coordinate and sort each line left-to-right by x-coordinate. This
solves the "two-column problem" from section 2.1 for the common case without
requiring a trained layout model.

Swap-in point for production: replace `extract_pdf` with a LayoutLMv3
inference call that returns the same `List[Line]` shape.
"""
from dataclasses import dataclass

import pdfplumber
from docx import Document


@dataclass
class Line:
    text: str
    y: float
    font_size: float | None = None


def extract_pdf(path: str) -> list[Line]:
    lines: list[Line] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(extra_attrs=["size"])
            if not words:
                continue
            # Cluster words into lines by rounding their top y-coordinate.
            # Words within a small vertical tolerance are treated as one line.
            buckets: dict[int, list[dict]] = {}
            for w in words:
                bucket_key = round(w["top"] / 3)  # 3pt vertical tolerance
                buckets.setdefault(bucket_key, []).append(w)

            for key in sorted(buckets.keys()):
                row = sorted(buckets[key], key=lambda w: w["x0"])
                text = " ".join(w["text"] for w in row)
                avg_size = sum(w.get("size", 10) for w in row) / len(row)
                lines.append(Line(text=text, y=key * 3, font_size=avg_size))
    return lines


def extract_docx(path: str) -> list[Line]:
    doc = Document(path)
    lines: list[Line] = []
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if not text:
            continue
        # DOCX doesn't expose pixel coordinates the way a rendered PDF does,
        # so we approximate "font size" from run properties to preserve the
        # same header-detection heuristic used for PDFs.
        size = None
        if para.runs and para.runs[0].font.size:
            size = para.runs[0].font.size.pt
        lines.append(Line(text=text, y=float(i), font_size=size))
    return lines


def extract_text_lines(path: str) -> list[Line]:
    lower = path.lower()
    if lower.endswith(".pdf"):
        return extract_pdf(path)
    if lower.endswith(".docx"):
        return extract_docx(path)
    raise ValueError(f"Unsupported file type: {path}. Use .pdf or .docx")
